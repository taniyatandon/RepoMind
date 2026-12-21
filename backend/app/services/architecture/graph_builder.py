from collections import defaultdict, deque
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
from typing import Any

from app.services.architecture.extractor import FileExtractionResult


@dataclass
class GraphNode:
    stable_id: str
    mermaid_id: str
    node_type: str
    name: str
    module: str | None = None
    file_path: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    language: str | None = None
    description: str | None = None
    responsibility: str | None = None
    signature: str | None = None
    extraction_method: str = "python_ast"
    verification_status: str = "verified"
    confidence: float = 1.0
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEdge:
    stable_id: str
    source_node_id: str
    target_node_id: str
    edge_type: str
    label: str | None = None
    file_path: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    extraction_method: str = "python_ast"
    verification_status: str = "verified"
    confidence: float = 1.0
    edge_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ArchitectureGraphData:
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    files_analyzed: int
    files_unparsed: int
    unparsed_files: list[str]
    languages_detected: list[str]
    coverage_summary: dict[str, Any]


def make_stable_id(node_type: str, file_path: str | None, name: str) -> str:
    norm_path = (file_path or "global").replace("\\", "/").strip().lstrip("/")
    raw = f"{node_type}:{norm_path}:{name}"
    if len(raw) <= 155:
        return raw
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    return f"{node_type}:{norm_path[:90]}:{digest}"


def make_mermaid_id(stable_id: str) -> str:
    digest = hashlib.sha1(stable_id.encode("utf-8")).hexdigest()[:10]
    return f"n_{digest}"


def _derive_module_name(file_path: str) -> str:
    parts = file_path.replace("\\", "/").strip("/").split("/")
    if len(parts) >= 2:
        return "/".join(parts[:-1])
    return "root"


def _resolve_import_to_repo_file(
    source_file: str,
    import_mod: str,
    is_relative: bool,
    level: int,
    all_files_set: set[str],
) -> str | None:
    src_norm = source_file.replace("\\", "/").lstrip("/")
    src_dir = "/".join(src_norm.split("/")[:-1])

    candidates: list[str] = []
    if is_relative or import_mod.startswith("."):
        base_parts = src_dir.split("/") if src_dir else []
        clean_mod = import_mod
        if import_mod.startswith("./"):
            clean_mod = import_mod[2:]
        elif import_mod.startswith("../"):
            up = 0
            while clean_mod.startswith("../"):
                up += 1
                clean_mod = clean_mod[3:]
            base_parts = base_parts[: max(0, len(base_parts) - up)]
        else:
            up = max(0, level - 1)
            base_parts = base_parts[: max(0, len(base_parts) - up)]
            clean_mod = import_mod.lstrip(".")

        if clean_mod.endswith((".js", ".jsx", ".mjs", ".ts", ".tsx")):
            clean_stem = clean_mod.rsplit(".", 1)[0]
            rel_base = "/".join([*base_parts, *clean_stem.split("/")]) if base_parts else clean_stem
            candidates.extend([f"{rel_base}.ts", f"{rel_base}.tsx", f"{rel_base}.js", f"{rel_base}.jsx"])
        elif "/" in clean_mod:
            rel_base = "/".join([*base_parts, *clean_mod.split("/")]) if base_parts else clean_mod
            candidates.extend([f"{rel_base}.ts", f"{rel_base}.tsx", f"{rel_base}.js", f"{rel_base}/index.ts", f"{rel_base}/index.tsx"])
        else:
            rel_base = "/".join([*base_parts, *clean_mod.split(".")]) if (base_parts and clean_mod) else clean_mod.replace(".", "/")
            candidates.extend([f"{rel_base}.py", f"{rel_base}/__init__.py", f"{rel_base}.ts", f"{rel_base}.tsx", f"{rel_base}.js"])
    else:
        mod_path = import_mod.replace(".", "/")
        if src_norm.endswith(".java"):
            # Prefer files inside the same Java source root / subproject
            java_candidates: list[str] = []
            if "/src/main/java/" in src_norm:
                java_root = src_norm.split("/src/main/java/", 1)[0] + "/src/main/java/"
                java_candidates.append(f"{java_root}{mod_path}.java")
            for cand in java_candidates:
                if cand in all_files_set:
                    return cand
            suffix = f"/{mod_path}.java"
            exact = f"{mod_path}.java"
            matches = [f for f in all_files_set if f == exact or f.endswith(suffix)]
            if matches:
                # Pick match sharing longest directory prefix with source_file
                src_parts = src_norm.split("/")
                matches.sort(
                    key=lambda m: sum(
                        1 for a, b in zip(src_parts, m.split("/")) if a == b
                    ),
                    reverse=True,
                )
                return matches[0]
            return None

        for prefix in ("", "backend/", "src/", "frontend/src/", "app/"):
            candidates.extend([
                f"{prefix}{mod_path}.py",
                f"{prefix}{mod_path}/__init__.py",
                f"{prefix}{mod_path}.ts",
                f"{prefix}{mod_path}.tsx",
                f"{prefix}{mod_path}.js",
                f"{prefix}{mod_path}/index.ts",
            ])

    for cand in candidates:
        clean = cand.lstrip("/")
        if clean in all_files_set:
            return clean
    return None


def _classify_file_role(file_path: str, ext_res: FileExtractionResult) -> str:
    low = "/" + file_path.lower().lstrip("/")
    stem = Path(low).stem
    if ext_res.entry_points and (
        "/main." in low or "/app." in low or "/server." in low or "/index." in low or stem.endswith("application")
    ):
        return "entrypoint"
    if ext_res.routes or "/routers/" in low or "/routes/" in low or "/controllers/" in low or "/controller/" in low or stem.endswith("controller"):
        return "router"
    if stem in ("auth", "security", "authorization") or "/auth/" in low or "/security/" in low or "securityconfig" in stem or "jwt" in stem:
        return "auth"
    if ext_res.config_entities or low.endswith(("config.py", "settings.py", "config.java", "properties.java")) or "/config/" in low:
        return "config"
    if ext_res.background_tasks or "/worker" in low or "/outbox" in low or "/jobs/" in low or "/tasks/" in low or "/events/" in low or "/kafka/" in low:
        return "worker"
    if "/repositories/" in low or "/repository/" in low or "/dao/" in low or "/database" in low or stem.endswith(("repository", "repositoryimpl", "dao")):
        return "repository"
    if ext_res.db_entities or "/models/" in low or "/model/" in low or "/entity/" in low or "/entities/" in low or low.endswith((".sql", ".prisma")):
        return "module"
    if "/services/" in low or "/service/" in low or "/service." in low or stem.endswith(("_service", "service", "serviceimpl")) or "/agents/" in low or "/providers/" in low or "/application/" in low or "/domain/" in low:
        return "service"
    return "file"


def _humanize_token(token: str) -> str:
    stem = Path(token).stem
    stem = re.sub(r"^(?:test_|use(?=[A-Z]))", "", stem)
    words = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", stem).replace("_", " ").replace("-", " ").split()
    cleaned = " ".join(w[0].upper() + w[1:] if len(w) > 1 else w.upper() for w in words if w)
    return cleaned or stem


def _component_bucket_for_node(node: GraphNode) -> tuple[str, str, str]:
    """
    Map an underlying file/service/entity node to a cohesive architectural component:
    returns (component_key, display_name, architectural_layer).
    Avoids merging unrelated modules simply because they share a directory.
    """
    orig_fp = (node.file_path or "").replace("\\", "/")
    fp = orig_fp.lower()
    orig_stem = Path(orig_fp).stem if orig_fp else node.name
    stem = orig_stem.lower()

    # 1. Explicit external systems stay individual logical integrations
    if node.node_type == "external_system":
        return f"external:{node.name.lower()}", node.name, "External Integrations"

    # 2. Explicit database entities stay distinct domain/table models for LLD clarity
    if node.node_type == "database_entity":
        return f"persistence:entity:{node.name.lower()}", f"{node.name} (Entity)", "Data & Persistence"

    # 3. Entrypoints & Startup
    if node.node_type == "entrypoint" or stem in ("main", "server", "run_backend", "cli") or stem.endswith("application"):
        return "entrypoint:app", "Application Entrypoint & Startup", "Entry Points"

    # 4. Configuration & Settings
    if node.node_type == "config" or stem in ("config", "settings") or "/config/" in fp or stem.endswith(("config", "properties")):
        if stem in ("config", "settings"):
            return "config:settings", "Configuration & Settings", "Core Infrastructure"
        return f"config:{stem}", _humanize_token(orig_stem), "Core Infrastructure"

    # 5. Auth & Ownership (strict auth/security symbols; excludes HTTP/tool sessions like Flask SessionMixin or JadxSession)
    if node.node_type == "auth" or stem in ("auth", "security", "authorization", "jwt", "oauth", "permissions", "rbac") or "/auth/" in fp or "/security/" in fp or "securityconfig" in stem:
        if stem in ("auth", "security", "authorization"):
            return "auth:security", "Auth & Ownership Validation", "Auth & Validation"
        return f"auth:{stem}", _humanize_token(orig_stem), "Auth & Validation"

    # 6. Persistence & Repositories / Data Access
    if node.node_type == "repository" or stem in ("database", "db") or "/repositories/" in fp or "/repository/" in fp or "/dao/" in fp or stem.endswith(("repository", "repositoryimpl", "dao")):
        if stem in ("database", "db"):
            return "persistence:data_access", "Data Access & Persistence Layer", "Data & Persistence"
        return f"persistence:{stem}", _humanize_token(orig_stem), "Data & Persistence"
    if any(k in stem for k in ("vector", "qdrant", "outbox", "reconcil", "backfill")):
        return "worker:vector_sync", "Vector Sync & Outbox Worker", "Background Workers"

    # 7. Background Workers & Ingestion
    if node.node_type == "worker" or any(k in stem for k in ("ingestion", "worker", "scheduler")) or "/jobs/" in fp or "/tasks/" in fp or "/events/" in fp or "/kafka/" in fp:
        if any(k in stem for k in ("ingestion", "worker", "scheduler")):
            return "worker:ingestion", "Background Ingestion & Workers", "Background Workers"
        return f"worker:{stem}", _humanize_token(orig_stem), "Background Workers"

    # 8. Frontend UI vs Backend API Routers vs Domain Services
    if any(seg in fp for seg in ("frontend/", "/components/", "/pages/", ".tsx", ".jsx")):
        if "architecture" in fp:
            return "ui:architecture", "Architecture Explorer UI", "Frontend UI"
        if "api" in stem:
            return "ui:api_client", "Frontend API Client", "Frontend UI"
        return "ui:dashboard", "Frontend Web Workspace", "Frontend UI"

    if node.node_type in ("router", "api_endpoint") or "/routers/" in fp or "/routes/" in fp or "/controllers/" in fp or "/controller/" in fp or stem.endswith("controller"):
        domain = _humanize_token(re.sub(r"(router|routes|controller)$", "", orig_stem, flags=re.IGNORECASE) or "core")
        if stem in ("architecture",):
            return "api:architecture", "API: Architecture Routes", "API Routes & Controllers"
        if stem in ("issues", "analysis", "pull_requests"):
            return "api:triage", "API: Issues, PRs & Analysis", "API Routes & Controllers"
        if stem in ("repositories", "jobs", "search", "conversations"):
            return "api:repos_chat", "API: Repos, Search & Chat", "API Routes & Controllers"
        if stem in ("auth", "system"):
            return "api:auth_system", "API: Auth & System Routes", "API Routes & Controllers"
        return f"api:{stem}", f"Controller: {domain}" if stem.endswith("controller") else f"API Router: {domain}", "API Routes & Controllers"

    # 9. AI / LLM / RAG Engines vs Domain Services vs Providers
    if any(k in stem for k in ("llm", "embedding", "rag", "triage", "solver")):
        if any(k in stem for k in ("triage", "solver", "prompts")):
            return "service:triage_agent", "AI Triage & Issue Solver Agent", "Application Services"
        return "service:rag_llm", "LLM, Embedding & RAG Service", "Application Services"
    if "architecture" in fp or stem in ("extractor", "graph_builder", "mermaid_generator", "diff_engine", "qa_service", "snapshot_service"):
        return "service:arch_intel", "Architecture Intelligence Service", "Application Services"
    if any(k in stem for k in ("github", "client", "mcp", "transport")) and "clientconfig" not in stem:
        return "integration:clients", "External Clients & Transports", "External Integrations"
    if stem.startswith("clientconfig"):
        return "config:client_registration", "Client Configuration Engine", "Core Infrastructure"
    if stem.startswith("apksignature") or stem.startswith("apkcert"):
        return "service:apk_signature", "APK Signature & Certificate", "Application Services"
    if stem.startswith("androidmanifest"):
        return "service:android_manifest", "Android Manifest Analyzer", "Application Services"
    if stem.startswith(("adb", "jadx", "apktool", "ghidra")):
        prefix = next(k for k in ("adb", "jadx", "apktool", "ghidra") if stem.startswith(k))
        return f"provider:{prefix}", f"{prefix.upper()} Analysis Provider", "Application Services"
    if node.node_type == "service" or "/services/" in fp or "/service/" in fp or "/application/" in fp or "/domain/" in fp or stem.endswith(("service", "serviceimpl")):
        human = _humanize_token(orig_stem)
        label = human if any(w in human.lower() for w in ("service", "impl")) else f"{human} Service"
        return f"service:{stem}", label, "Application Services"

    # Fallback: preserve original CamelCase/snake_case module label
    return f"module:{stem}", _humanize_token(orig_stem), "Core Infrastructure"


def build_architecture_graph(
    extractions: list[FileExtractionResult],
) -> ArchitectureGraphData:
    """
    Converts deterministic per-file extractions into a traced ArchitectureGraphData
    with explicit relationships (`verified` vs `inferred`), execution/data-flow evidence,
    and cohesive clickable `component` abstractions.
    """
    nodes_by_id: dict[str, GraphNode] = {}
    edges_by_id: dict[str, GraphEdge] = {}
    all_files = {e.file_path.replace("\\", "/").lstrip("/") for e in extractions}

    def add_node(node: GraphNode) -> GraphNode:
        if node.stable_id not in nodes_by_id:
            nodes_by_id[node.stable_id] = node
        return nodes_by_id[node.stable_id]

    def add_edge(
        src_id: str,
        tgt_id: str,
        edge_type: str,
        label: str | None = None,
        file_path: str | None = None,
        start_line: int | None = None,
        end_line: int | None = None,
        extraction_method: str = "python_ast",
        verification_status: str = "verified",
        confidence: float = 1.0,
        edge_metadata: dict[str, Any] | None = None,
    ) -> None:
        if src_id == tgt_id:
            return
        eid = f"{edge_type}:{src_id}->{tgt_id}"
        if len(eid) > 175:
            eid = f"{edge_type}:{hashlib.sha1(eid.encode('utf-8')).hexdigest()[:16]}"
        if eid not in edges_by_id:
            edges_by_id[eid] = GraphEdge(
                stable_id=eid,
                source_node_id=src_id,
                target_node_id=tgt_id,
                edge_type=edge_type,
                label=label,
                file_path=file_path,
                start_line=start_line,
                end_line=end_line,
                extraction_method=extraction_method,
                verification_status=verification_status,
                confidence=confidence,
                edge_metadata=edge_metadata or {},
            )

    file_node_by_path: dict[str, GraphNode] = {}
    db_node_by_name: dict[str, GraphNode] = {}
    symbol_node_by_name: dict[str, GraphNode] = {}
    auth_node_by_name: dict[str, GraphNode] = {}
    ext_node_by_pkg: dict[str, GraphNode] = {}

    unparsed_files: list[str] = []
    languages: set[str] = set()

    # Pass 1: Materialize module, role-typed file, class, top-level function, endpoint, DB entity, and external nodes
    for ext in extractions:
        fp = ext.file_path.replace("\\", "/").lstrip("/")
        if ext.language and ext.language != "text":
            languages.add(ext.language)
        if not ext.parsed_ok:
            unparsed_files.append(fp)

        mod_name = _derive_module_name(fp)
        mod_node = add_node(
            GraphNode(
                stable_id=make_stable_id("module", mod_name, mod_name),
                mermaid_id=make_mermaid_id(make_stable_id("module", mod_name, mod_name)),
                node_type="module",
                name=mod_name,
                module=mod_name,
                file_path=fp,
                start_line=1,
                end_line=max(1, ext.line_count),
                language=ext.language,
                description=f"Source module `{mod_name}`",
                extraction_method=ext.extraction_method,
                verification_status="verified",
            )
        )

        file_role = _classify_file_role(fp, ext)
        role_desc = (
            ext.docstring[:260]
            if ext.docstring
            else f"{file_role.title()} `{Path(fp).name}` ({len(ext.classes)} classes, {len(ext.functions)} functions, {len(ext.routes)} routes)"
        )
        file_node = add_node(
            GraphNode(
                stable_id=make_stable_id(file_role, fp, Path(fp).name),
                mermaid_id=make_mermaid_id(make_stable_id(file_role, fp, Path(fp).name)),
                node_type=file_role,
                name=Path(fp).name,
                module=mod_name,
                file_path=fp,
                start_line=1,
                end_line=max(1, ext.line_count),
                language=ext.language,
                description=role_desc,
                responsibility=f"{len(ext.classes)} classes, {len(ext.functions)} functions, {len(ext.routes)} routes",
                extraction_method=ext.extraction_method,
                verification_status="verified" if ext.parsed_ok else "unknown",
                attributes={
                    "classes": [c.name for c in ext.classes],
                    "functions": [f.name for f in ext.functions[:25]],
                    "methods": [
                        m.get("signature") or m.get("name")
                        for c in ext.classes
                        for m in (c.methods or [])
                        if isinstance(m, dict)
                    ][:20],
                    "fields": [a for c in ext.classes for a in (c.attributes or [])][:15],
                    "stereotype": next((c.stereotype for c in ext.classes if c.stereotype), None),
                    "routes": [f"{r.method} {r.path}" for r in ext.routes],
                    "db_entities": [d["name"] for d in ext.db_entities],
                    "entry_points": ext.entry_points,
                    "auth_dependencies": ext.auth_dependencies,
                },
            )
        )
        file_node_by_path[fp] = file_node
        add_edge(mod_node.stable_id, file_node.stable_id, "contains", label="contains", file_path=fp, start_line=1, end_line=1, extraction_method=ext.extraction_method)

        for cls in ext.classes:
            if cls.is_db_model:
                continue
            c_node = add_node(
                GraphNode(
                    stable_id=make_stable_id("class", fp, cls.name),
                    mermaid_id=make_mermaid_id(make_stable_id("class", fp, cls.name)),
                    node_type="class",
                    name=cls.name,
                    module=mod_name,
                    file_path=fp,
                    start_line=cls.start_line,
                    end_line=cls.end_line,
                    language=ext.language,
                    description=cls.docstring[:240] if cls.docstring else f"Class `{cls.name}`",
                    responsibility=f"Class `{cls.name}` with {len(cls.methods)} method(s) in `{fp}`",
                    signature=f"class {cls.name}({', '.join(cls.bases)})" if cls.bases else f"class {cls.name}",
                    extraction_method=ext.extraction_method,
                    verification_status="verified",
                    attributes={
                        "bases": cls.bases,
                        "methods": cls.methods[:25],
                        "attributes": cls.attributes[:20],
                        "stereotype": cls.stereotype,
                    },
                )
            )
            symbol_node_by_name[cls.name] = c_node
            if file_role == "auth":
                auth_node_by_name[cls.name] = c_node
            add_edge(file_node.stable_id, c_node.stable_id, "defines", label="defines", file_path=fp, start_line=cls.start_line, end_line=cls.end_line, extraction_method=ext.extraction_method)

        for fn in ext.functions:
            if fn.owner_class is not None:
                continue
            f_node = add_node(
                GraphNode(
                    stable_id=make_stable_id("function", fp, fn.name),
                    mermaid_id=make_mermaid_id(make_stable_id("function", fp, fn.name)),
                    node_type="function",
                    name=fn.name,
                    module=mod_name,
                    file_path=fp,
                    start_line=fn.start_line,
                    end_line=fn.end_line,
                    language=ext.language,
                    description=fn.docstring[:200] if fn.docstring else None,
                    responsibility=f"Function `{fn.name}` in `{fp}`",
                    signature=fn.signature,
                    extraction_method=ext.extraction_method,
                    verification_status="verified",
                    attributes={"decorators": fn.decorators, "calls": fn.calls[:20]},
                )
            )
            symbol_node_by_name[fn.name] = f_node
            if file_role == "auth" or fn.name in ("get_current_user", "get_owned_repository", "verify_password"):
                auth_node_by_name[fn.name] = f_node
            add_edge(file_node.stable_id, f_node.stable_id, "defines", label="defines", file_path=fp, start_line=fn.start_line, end_line=fn.end_line, extraction_method=ext.extraction_method)

        for route in ext.routes:
            route_label = f"{route.method} {route.path}"
            r_node = add_node(
                GraphNode(
                    stable_id=make_stable_id("api_endpoint", fp, f"{route.method}:{route.path}:{route.handler_name}"),
                    mermaid_id=make_mermaid_id(make_stable_id("api_endpoint", fp, f"{route.method}:{route.path}:{route.handler_name}")),
                    node_type="api_endpoint",
                    name=route_label,
                    module=mod_name,
                    file_path=fp,
                    start_line=route.start_line,
                    end_line=route.end_line,
                    language=ext.language,
                    description=f"API endpoint `{route_label}` handled by `{route.handler_name}`",
                    responsibility=f"Exposes `{route_label}` via handler `{route.handler_name}`",
                    signature=route.response_model,
                    extraction_method=ext.extraction_method,
                    verification_status="verified",
                    attributes={
                        "http_method": route.method,
                        "route_path": route.path,
                        "handler_name": route.handler_name,
                        "response_model": route.response_model,
                        "auth_dependencies": route.auth_dependencies,
                    },
                )
            )
            add_edge(file_node.stable_id, r_node.stable_id, "routes_to", label="exposes", file_path=fp, start_line=route.start_line, end_line=route.end_line, extraction_method=ext.extraction_method)

        for ent in ext.db_entities:
            db_node = add_node(
                GraphNode(
                    stable_id=make_stable_id("database_entity", fp, ent["name"]),
                    mermaid_id=make_mermaid_id(make_stable_id("database_entity", fp, ent["name"])),
                    node_type="database_entity",
                    name=ent["name"],
                    module=mod_name,
                    file_path=fp,
                    start_line=ent["start_line"],
                    end_line=ent["end_line"],
                    language=ext.language,
                    description=f"Database table `{ent['table_name']}`",
                    responsibility=f"Persists `{ent['table_name']}` records ({len(ent.get('columns', []))} columns)",
                    extraction_method=ext.extraction_method,
                    verification_status="verified",
                    attributes={
                        "table_name": ent["table_name"],
                        "columns": ent.get("columns", []),
                        "foreign_keys": ent.get("foreign_keys", []),
                        "relationships": ent.get("relationships", []),
                    },
                )
            )
            db_node_by_name[ent["name"].lower()] = db_node
            db_node_by_name[str(ent["table_name"]).lower()] = db_node
            add_edge(file_node.stable_id, db_node.stable_id, "defines", label="models", file_path=fp, start_line=ent["start_line"], end_line=ent["end_line"], extraction_method=ext.extraction_method)

        for svc in ext.deployment_services:
            svc_node = add_node(
                GraphNode(
                    stable_id=make_stable_id("external_system", fp, svc["name"]),
                    mermaid_id=make_mermaid_id(make_stable_id("external_system", fp, svc["name"])),
                    node_type="external_system",
                    name=svc["name"],
                    module="deployment",
                    file_path=fp,
                    start_line=svc["line"],
                    end_line=svc["line"],
                    language=ext.language,
                    description=f"Deployment container/service `{svc['name']}` ({svc.get('image') or 'build'})",
                    responsibility=f"Runtime service `{svc['name']}` defined in `{fp}`",
                    extraction_method=ext.extraction_method,
                    verification_status="verified",
                    attributes={"image": svc.get("image"), "depends_on": svc.get("depends_on", [])},
                )
            )
            ext_node_by_pkg[svc["name"].lower()] = svc_node
            add_edge(file_node.stable_id, svc_node.stable_id, "initializes", label="configures", file_path=fp, start_line=svc["line"], end_line=svc["line"], extraction_method=ext.extraction_method)

    # Second quick pass: Docker compose service-to-service depends_on
    for ext in extractions:
        fp = ext.file_path.replace("\\", "/").lstrip("/")
        for svc in ext.deployment_services:
            src_node = ext_node_by_pkg.get(svc["name"].lower())
            if not src_node:
                continue
            for dep_name in svc.get("depends_on", []):
                tgt_node = ext_node_by_pkg.get(dep_name.lower())
                if tgt_node:
                    add_edge(src_node.stable_id, tgt_node.stable_id, "depends_on", label="depends_on", file_path=fp, start_line=svc["line"], end_line=svc["line"], extraction_method="config_parser")

    # Pass 2: Connect verified imports, external integrations, router wiring, calls, auth, workers, DB reads/writes
    for ext in extractions:
        fp = ext.file_path.replace("\\", "/").lstrip("/")
        src_file_node = file_node_by_path.get(fp)
        if not src_file_node:
            continue

        imported_files: dict[str, int] = {}
        imported_symbol_to_file: dict[str, str] = {}
        for imp in ext.imports:
            if imp.module.endswith(".*") and fp.endswith(".java"):
                pkg_slash = imp.module[:-2].replace(".", "/")
                for cand_fp in all_files:
                    if f"/{pkg_slash}/" in f"/{cand_fp}" and cand_fp != fp:
                        imported_files[cand_fp] = imp.line
                        stem_sym = Path(cand_fp).stem
                        imported_symbol_to_file[stem_sym] = cand_fp
                        if cand_fp in file_node_by_path:
                            add_edge(
                                src_file_node.stable_id,
                                file_node_by_path[cand_fp].stable_id,
                                "imports",
                                label="imports",
                                file_path=fp,
                                start_line=imp.line,
                                end_line=imp.line,
                                extraction_method=ext.extraction_method,
                            )
                continue
            target_fp = _resolve_import_to_repo_file(
                source_file=fp,
                import_mod=imp.module,
                is_relative=imp.is_relative,
                level=imp.level,
                all_files_set=all_files,
            )
            if target_fp and target_fp in file_node_by_path:
                imported_files[target_fp] = imp.line
                for sym in imp.names:
                    imported_symbol_to_file[sym] = target_fp
                tgt_node = file_node_by_path[target_fp]
                add_edge(
                    src_file_node.stable_id,
                    tgt_node.stable_id,
                    "imports",
                    label="imports",
                    file_path=fp,
                    start_line=imp.line,
                    end_line=imp.line,
                    extraction_method=ext.extraction_method,
                    edge_metadata={"imported_names": imp.names[:10]},
                )

        # External integrations grounded in imports / client calls
        for integration in ext.external_integrations:
            pkg = integration["package"]
            label = integration["name"]
            ext_sys = add_node(
                GraphNode(
                    stable_id=make_stable_id("external_system", None, pkg),
                    mermaid_id=make_mermaid_id(make_stable_id("external_system", None, pkg)),
                    node_type="external_system",
                    name=label,
                    module="external",
                    file_path=fp,
                    start_line=integration["line"],
                    end_line=integration["line"],
                    description=f"External integration `{label}` (`{pkg}`)",
                    responsibility=f"External {integration['kind'].replace('_', ' ')} dependency `{label}`",
                    extraction_method=ext.extraction_method,
                    verification_status="verified",
                    attributes={"package": pkg, "kind": integration["kind"]},
                )
            )
            ext_node_by_pkg[pkg.lower()] = ext_sys
            add_edge(
                src_file_node.stable_id,
                ext_sys.stable_id,
                "depends_on",
                label=f"uses {pkg}",
                file_path=fp,
                start_line=integration["line"],
                end_line=integration["line"],
                extraction_method=ext.extraction_method,
            )

        # Router inclusion (`app.include_router(x.router)`) -> verified initializes/routes_to
        for inc in ext.router_includes:
            tgt_expr = inc.get("target", "")
            mod_prefix = tgt_expr.split(".")[0].strip()
            target_fp = imported_symbol_to_file.get(mod_prefix)
            if not target_fp:
                for cand_fp in imported_files:
                    if Path(cand_fp).stem == mod_prefix:
                        target_fp = cand_fp
                        break
            if target_fp and target_fp in file_node_by_path:
                add_edge(
                    src_file_node.stable_id,
                    file_node_by_path[target_fp].stable_id,
                    "initializes",
                    label="mounts router",
                    file_path=fp,
                    start_line=inc["line"],
                    end_line=inc["line"],
                    extraction_method=ext.extraction_method,
                )

        # Auth dependencies (`Depends(get_current_user)`, `get_owned_repository`)
        for auth_sym in ext.auth_dependencies:
            tgt_auth = auth_node_by_name.get(auth_sym)
            if tgt_auth and tgt_auth.file_path != fp:
                add_edge(
                    src_file_node.stable_id,
                    tgt_auth.stable_id,
                    "depends_on",
                    label=f"auth ({auth_sym})",
                    file_path=fp,
                    start_line=1,
                    end_line=1,
                    extraction_method=ext.extraction_method,
                )

        # Background workers / task dispatch (`background_tasks.add_task(...)`, `create_task`)
        for bg in ext.background_tasks:
            tgt_sym = bg.get("target", "")
            tgt_cls_or_fn = tgt_sym.split(".")[0]
            tgt_node = symbol_node_by_name.get(tgt_cls_or_fn)
            if tgt_node is None and "." in tgt_sym:
                # Try imported symbol file
                cand_fp = imported_symbol_to_file.get(tgt_cls_or_fn)
                if cand_fp and cand_fp in file_node_by_path:
                    tgt_node = file_node_by_path[cand_fp]
            if tgt_node:
                add_edge(
                    src_file_node.stable_id,
                    tgt_node.stable_id,
                    "publishes_to",
                    label=f"enqueues ({bg['kind']})",
                    file_path=fp,
                    start_line=bg["line"],
                    end_line=bg["line"],
                    extraction_method=ext.extraction_method,
                )

        # Class inheritance & class-to-class instantiation / calls across files
        for cls in ext.classes:
            cls_node = symbol_node_by_name.get(cls.name)
            if not cls_node:
                continue
            for base in cls.bases:
                base_clean = base.split(".")[-1]
                if base_clean in symbol_node_by_name:
                    add_edge(
                        cls_node.stable_id,
                        symbol_node_by_name[base_clean].stable_id,
                        "inherits",
                        label="inherits",
                        file_path=fp,
                        start_line=cls.start_line,
                        end_line=cls.start_line,
                        extraction_method=ext.extraction_method,
                    )
            for inst_name in cls.instantiations:
                if inst_name in db_node_by_name and not cls.is_db_model:
                    add_edge(src_file_node.stable_id, db_node_by_name[inst_name].stable_id, "uses_model", label="instantiates", file_path=fp, start_line=cls.start_line, end_line=cls.end_line, extraction_method=ext.extraction_method)
                    add_edge(cls_node.stable_id, db_node_by_name[inst_name].stable_id, "uses_model", label="instantiates", file_path=fp, start_line=cls.start_line, end_line=cls.end_line, extraction_method=ext.extraction_method)
                elif inst_name in symbol_node_by_name and symbol_node_by_name[inst_name].file_path != fp:
                    tgt_sym = symbol_node_by_name[inst_name]
                    add_edge(cls_node.stable_id, tgt_sym.stable_id, "calls", label=f"calls {inst_name}", file_path=fp, start_line=cls.start_line, end_line=cls.end_line, extraction_method=ext.extraction_method)
                    if tgt_sym.file_path in file_node_by_path:
                        add_edge(
                            src_file_node.stable_id,
                            file_node_by_path[tgt_sym.file_path].stable_id,
                            "calls",
                            label=f"calls {inst_name}",
                            file_path=fp,
                            start_line=cls.start_line,
                            end_line=cls.end_line,
                            extraction_method=ext.extraction_method,
                        )
            for ref in cls.referenced_names:
                if ref.lower() in db_node_by_name and not cls.is_db_model:
                    add_edge(src_file_node.stable_id, db_node_by_name[ref.lower()].stable_id, "uses_model", label=f"uses {ref}", file_path=fp, start_line=cls.start_line, end_line=cls.end_line, extraction_method=ext.extraction_method)
                    add_edge(cls_node.stable_id, db_node_by_name[ref.lower()].stable_id, "uses_model", label=f"uses {ref}", file_path=fp, start_line=cls.start_line, end_line=cls.end_line, extraction_method=ext.extraction_method)
                if ref in imported_symbol_to_file and imported_symbol_to_file[ref] in file_node_by_path and imported_symbol_to_file[ref] != fp:
                    tgt_fp = imported_symbol_to_file[ref]
                    add_edge(
                        src_file_node.stable_id,
                        file_node_by_path[tgt_fp].stable_id,
                        "calls",
                        label=f"uses {ref}",
                        file_path=fp,
                        start_line=cls.start_line,
                        end_line=cls.end_line,
                        extraction_method=ext.extraction_method,
                    )
                    if ref in symbol_node_by_name and symbol_node_by_name[ref].file_path == tgt_fp:
                        add_edge(
                            cls_node.stable_id,
                            symbol_node_by_name[ref].stable_id,
                            "calls",
                            label=f"uses {ref}",
                            file_path=fp,
                            start_line=cls.start_line,
                            end_line=cls.end_line,
                            extraction_method=ext.extraction_method,
                        )

        # DB model foreign keys & relationships
        for ent in ext.db_entities:
            src_db = db_node_by_name.get(ent["name"].lower())
            if not src_db:
                continue
            for fk in ent.get("foreign_keys", []):
                target_tbl = fk.split(".")[0].lower()
                if target_tbl in db_node_by_name:
                    add_edge(
                        src_db.stable_id,
                        db_node_by_name[target_tbl].stable_id,
                        "db_relation",
                        label=f"FK -> {target_tbl}",
                        file_path=fp,
                        start_line=ent["start_line"],
                        end_line=ent["end_line"],
                        extraction_method=ext.extraction_method,
                    )
            for rel_target in ent.get("relationships", []):
                rt_low = rel_target.lower()
                if rt_low in db_node_by_name:
                    add_edge(
                        src_db.stable_id,
                        db_node_by_name[rt_low].stable_id,
                        "db_relation",
                        label=f"relates -> {rel_target}",
                        file_path=fp,
                        start_line=ent["start_line"],
                        end_line=ent["end_line"],
                        extraction_method=ext.extraction_method,
                    )

        # Verified explicit DB read/write operations
        for op in ext.db_operations:
            model_key = str(op.get("model") or "").lower()
            if model_key in db_node_by_name and not src_file_node.attributes.get("db_entities"):
                add_edge(
                    src_file_node.stable_id,
                    db_node_by_name[model_key].stable_id,
                    op["op"],
                    label=f"{op['op']} ({op['via']})",
                    file_path=fp,
                    start_line=op["line"],
                    end_line=op["line"],
                    extraction_method=ext.extraction_method,
                )

        # Static route -> handler/service/DB/auth connections
        for route in ext.routes:
            r_id = make_stable_id("api_endpoint", fp, f"{route.method}:{route.path}:{route.handler_name}")
            # Verified route -> handler function or controller class inside same file
            handler_fn_id = make_stable_id("function", fp, route.handler_name)
            if handler_fn_id in nodes_by_id:
                add_edge(r_id, handler_fn_id, "routes_to", label="handled by", file_path=fp, start_line=route.start_line, end_line=route.end_line, extraction_method=ext.extraction_method)
            elif route.router_var:
                ctrl_cls_id = make_stable_id("class", fp, route.router_var)
                if ctrl_cls_id in nodes_by_id:
                    add_edge(r_id, ctrl_cls_id, "routes_to", label=f"{route.handler_name}()", file_path=fp, start_line=route.start_line, end_line=route.end_line, extraction_method=ext.extraction_method)

            for auth_sym in route.auth_dependencies:
                if auth_sym in auth_node_by_name:
                    add_edge(r_id, auth_node_by_name[auth_sym].stable_id, "depends_on", label=f"auth ({auth_sym})", file_path=fp, start_line=route.start_line, end_line=route.start_line, extraction_method=ext.extraction_method)

            for ref in route.referenced_names:
                ref_low = ref.lower()
                if ref_low in db_node_by_name:
                    add_edge(r_id, db_node_by_name[ref_low].stable_id, "uses_model", label="uses model", file_path=fp, start_line=route.start_line, end_line=route.end_line, extraction_method=ext.extraction_method)
                if ref in symbol_node_by_name and symbol_node_by_name[ref].file_path != fp:
                    add_edge(r_id, symbol_node_by_name[ref].stable_id, "calls", label=ref, file_path=fp, start_line=route.start_line, end_line=route.end_line, extraction_method=ext.extraction_method)

            # Inferred fallback ONLY if route imports a service module not directly matched via symbol_node_by_name
            for imp_fp, imp_ln in imported_files.items():
                imp_node = file_node_by_path.get(imp_fp)
                if imp_node and imp_node.node_type in ("service", "worker", "repository"):
                    add_edge(
                        r_id,
                        imp_node.stable_id,
                        "routes_to",
                        label="delegates (inferred)",
                        file_path=fp,
                        start_line=route.start_line,
                        end_line=route.end_line,
                        extraction_method=ext.extraction_method,
                        verification_status="inferred",
                        confidence=0.75,
                        edge_metadata={"provenance_reason": f"Router `{fp}` imports `{imp_fp}` at line {imp_ln}"},
                    )

        # Function-level calls & DB references
        for fn in ext.functions:
            for inst in fn.instantiations:
                if inst in symbol_node_by_name and symbol_node_by_name[inst].file_path != fp:
                    tgt_sym = symbol_node_by_name[inst]
                    add_edge(
                        src_file_node.stable_id,
                        file_node_by_path[tgt_sym.file_path].stable_id if tgt_sym.file_path in file_node_by_path else tgt_sym.stable_id,
                        "calls",
                        label=f"calls {inst}",
                        file_path=fp,
                        start_line=fn.start_line,
                        end_line=fn.end_line,
                        extraction_method=ext.extraction_method,
                    )
            for ref in fn.referenced_names:
                if ref.lower() in db_node_by_name and not src_file_node.attributes.get("db_entities"):
                    add_edge(
                        src_file_node.stable_id,
                        db_node_by_name[ref.lower()].stable_id,
                        "uses_model",
                        label="uses model",
                        file_path=fp,
                        start_line=fn.start_line,
                        end_line=fn.end_line,
                        extraction_method=ext.extraction_method,
                    )
                if ref in imported_symbol_to_file and imported_symbol_to_file[ref] != fp:
                    tgt_fp = imported_symbol_to_file[ref]
                    if tgt_fp in file_node_by_path:
                        add_edge(
                            src_file_node.stable_id,
                            file_node_by_path[tgt_fp].stable_id,
                            "calls",
                            label=f"calls {ref}",
                            file_path=fp,
                            start_line=fn.start_line,
                            end_line=fn.end_line,
                            extraction_method=ext.extraction_method,
                        )

    # Pass 3: Build Cohesive Architectural Component Abstractions (`node_type="component"`)
    # preserving 100% source file traceability and verified/inferred provenance
    comp_members: dict[str, list[GraphNode]] = defaultdict(list)
    comp_meta: dict[str, tuple[str, str]] = {}
    node_to_comp_id: dict[str, str] = {}

    for node in list(nodes_by_id.values()):
        if node.node_type in ("module", "class", "function", "component"):
            continue
        ckey, cname, clayer = _component_bucket_for_node(node)
        comp_stable = f"component:{ckey}"
        comp_members[comp_stable].append(node)
        comp_meta[comp_stable] = (cname, clayer)
        node_to_comp_id[node.stable_id] = comp_stable

    # Also map class/function children to their owning file's component so route->class edges lift cleanly to components
    for node in list(nodes_by_id.values()):
        if node.node_type in ("class", "function") and node.file_path:
            fp_clean = node.file_path.replace("\\", "/").lstrip("/")
            if fp_clean in file_node_by_path:
                f_sid = file_node_by_path[fp_clean].stable_id
                if f_sid in node_to_comp_id:
                    node_to_comp_id[node.stable_id] = node_to_comp_id[f_sid]

    for comp_id, members in comp_members.items():
        cname, clayer = comp_meta[comp_id]
        source_files = sorted({m.file_path for m in members if m.file_path})
        member_ids = [m.stable_id for m in members]
        apis = [m.name for m in members if m.node_type == "api_endpoint"]
        db_models = [m.name for m in members if m.node_type == "database_entity"]
        classes: list[str] = []
        methods: list[str] = []
        fields: list[str] = []
        stereotypes: list[str] = []
        for m in members:
            classes.extend(m.attributes.get("classes") or [])
            methods.extend(m.attributes.get("methods") or [])
            fields.extend(m.attributes.get("fields") or [])
            if m.attributes.get("stereotype"):
                stereotypes.append(str(m.attributes["stereotype"]))
            for col in (m.attributes.get("columns") or [])[:5]:
                if isinstance(col, dict) and col.get("name"):
                    pk_tag = " PK" if col.get("primary_key") else ""
                    fields.append(f"{col['name']}: {col.get('type', 'any')}{pk_tag}")

        resp_parts: list[str] = [f"{clayer} component"]
        if apis:
            resp_parts.append(f"exposes {len(apis)} API endpoint(s)")
        if db_models:
            resp_parts.append(f"models {len(db_models)} DB entity(s)")
        if classes:
            resp_parts.append(f"contains {', '.join(classes[:4])}")
        elif source_files:
            resp_parts.append(f"backed by {len(source_files)} file(s)")

        primary_member = next((m for m in members if m.file_path), members[0])
        comp_node = add_node(
            GraphNode(
                stable_id=comp_id,
                mermaid_id=make_mermaid_id(comp_id),
                node_type="component",
                name=cname,
                module=primary_member.module,
                file_path=source_files[0] if source_files else None,
                start_line=primary_member.start_line or 1,
                end_line=primary_member.end_line or 1,
                language=primary_member.language,
                description="; ".join(resp_parts),
                responsibility="; ".join(resp_parts),
                extraction_method=primary_member.extraction_method,
                verification_status="verified",
                attributes={
                    "layer": clayer,
                    "source_files": source_files,
                    "member_node_ids": member_ids,
                    "apis": apis[:20],
                    "db_entities": db_models[:20],
                    "classes": list(dict.fromkeys(classes))[:20],
                    "methods": list(dict.fromkeys(methods))[:15],
                    "fields": list(dict.fromkeys(fields))[:12],
                    "stereotype": stereotypes[0] if stereotypes else None,
                },
            )
        )
        # Keep deterministic traceability edges component -> primary files (not displayed as noise edges in architecture view)
        for m in members[:20]:
            add_edge(comp_node.stable_id, m.stable_id, "contains", label="aggregates", file_path=m.file_path, start_line=m.start_line, end_line=m.end_line, extraction_method=m.extraction_method)

    # Aggregate verified/inferred inter-component relationships
    edge_agg: dict[tuple[str, str, str], dict[str, Any]] = {}
    _PRIORITY_EDGE_TYPES = {"routes_to", "initializes", "publishes_to", "consumes_from", "reads_from", "writes_to", "uses_model", "calls", "depends_on", "inherits", "imports"}
    for e in list(edges_by_id.values()):
        if e.edge_type not in _PRIORITY_EDGE_TYPES:
            continue
        c_src = node_to_comp_id.get(e.source_node_id)
        c_tgt = node_to_comp_id.get(e.target_node_id)
        if not c_src or not c_tgt or c_src == c_tgt:
            continue
        key = (c_src, c_tgt, e.edge_type)
        bucket = edge_agg.setdefault(
            key,
            {
                "verified": False,
                "count": 0,
                "file_path": e.file_path,
                "start_line": e.start_line,
                "label": e.label or e.edge_type,
                "samples": [],
            },
        )
        bucket["count"] += 1
        if e.verification_status == "verified":
            bucket["verified"] = True
            bucket["file_path"] = e.file_path
            bucket["start_line"] = e.start_line
            if e.label and "inferred" not in e.label:
                bucket["label"] = e.label
        if e.file_path and len(bucket["samples"]) < 4:
            bucket["samples"].append(f"{e.file_path}:{e.start_line or 1}")

    for (c_src, c_tgt, etype), info in edge_agg.items():
        # Suppress low-signal `imports` between two components if stronger semantic edge already connects them
        if etype == "imports" and any(
            (c_src, c_tgt, stronger) in edge_agg
            for stronger in ("routes_to", "initializes", "calls", "publishes_to", "reads_from", "writes_to", "uses_model", "depends_on")
        ):
            continue
        v_status = "verified" if info["verified"] else "inferred"
        lbl = info["label"] if v_status == "verified" else f"{etype} (inferred)"
        add_edge(
            c_src,
            c_tgt,
            etype,
            label=lbl,
            file_path=info["file_path"],
            start_line=info["start_line"],
            end_line=info["start_line"],
            extraction_method="graph_aggregation",
            verification_status=v_status,
            confidence=1.0 if v_status == "verified" else 0.75,
            edge_metadata={
                "evidence_count": info["count"],
                "sample_citations": info["samples"],
            },
        )

    node_list = list(nodes_by_id.values())
    edge_list = list(edges_by_id.values())
    coverage_summary = {
        "files_analyzed": len(extractions),
        "files_unparsed": len(unparsed_files),
        "components": sum(1 for n in node_list if n.node_type == "component"),
        "modules": sum(1 for n in node_list if n.node_type == "module"),
        "services_and_files": sum(1 for n in node_list if n.node_type in ("file", "service", "router", "worker", "entrypoint", "auth", "repository")),
        "classes": sum(1 for n in node_list if n.node_type == "class"),
        "functions": sum(1 for n in node_list if n.node_type == "function"),
        "api_endpoints": sum(1 for n in node_list if n.node_type == "api_endpoint"),
        "database_entities": sum(1 for n in node_list if n.node_type == "database_entity"),
        "edges_total": len(edge_list),
    }

    return ArchitectureGraphData(
        nodes=node_list,
        edges=edge_list,
        files_analyzed=len(extractions),
        files_unparsed=len(unparsed_files),
        unparsed_files=unparsed_files,
        languages_detected=sorted(languages),
        coverage_summary=coverage_summary,
    )


def _subgraph_has_directed_cycle(node_ids: set[str], edges: list[Any]) -> bool:
    """Detect genuine directed cycles (including multi-node cycles and self-loops) via 3-color DFS."""
    adj: dict[str, list[str]] = {}
    for e in edges:
        src = e.source_node_id
        tgt = e.target_node_id
        if src in node_ids and tgt in node_ids:
            if src == tgt:
                return True
            adj.setdefault(src, []).append(tgt)

    color: dict[str, int] = {}
    for start in node_ids:
        if color.get(start, 0) != 0:
            continue
        stack: list[tuple[str, int]] = [(start, 0)]
        color[start] = 1
        while stack:
            node, idx = stack[-1]
            neighbors = adj.get(node, ())
            if idx < len(neighbors):
                stack[-1] = (node, idx + 1)
                nxt = neighbors[idx]
                nxt_color = color.get(nxt, 0)
                if nxt_color == 1:
                    return True
                if nxt_color == 0:
                    color[nxt] = 1
                    stack.append((nxt, 0))
            else:
                color[node] = 2
                stack.pop()
    return False


def traverse_node_dependencies(
    nodes: list[Any],
    edges: list[Any],
    root_node_id: str,
    depth: int = 1,
) -> tuple[list[Any], list[Any], bool]:
    """
    Cycle-safe undirected neighborhood BFS around `root_node_id` across incoming and outgoing edges.
    - `depth == -1` traverses the entire connected component containing `root_node_id`.
    - Returns `(reachable_nodes, connecting_edges, has_cycles)` where `has_cycles` reflects
      true directed dependency cycles (including self-loops) within the reachable subgraph.
    """
    node_map = {n.stable_id: n for n in nodes}
    if root_node_id not in node_map:
        return [], [], False

    adj: dict[str, list[str]] = {}
    for e in edges:
        adj.setdefault(e.source_node_id, []).append(e.target_node_id)
        adj.setdefault(e.target_node_id, []).append(e.source_node_id)

    visited: set[str] = {root_node_id}
    queue: deque[tuple[str, int]] = deque([(root_node_id, 0)])

    while queue:
        curr, dist = queue.popleft()
        if depth != -1 and dist >= depth:
            continue
        for nbr in adj.get(curr, ()):
            if nbr in visited:
                continue
            visited.add(nbr)
            queue.append((nbr, dist + 1))

    sub_nodes = [node_map[nid] for nid in visited if nid in node_map]
    sub_edges = [
        e for e in edges
        if e.source_node_id in visited and e.target_node_id in visited
    ]
    has_cycles = _subgraph_has_directed_cycle(visited, sub_edges)
    return sub_nodes, sub_edges, has_cycles

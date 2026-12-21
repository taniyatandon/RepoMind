import ast
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any


@dataclass
class ExtractedImport:
    module: str
    names: list[str] = field(default_factory=list)
    line: int = 1
    is_relative: bool = False
    level: int = 0


@dataclass
class ExtractedClass:
    name: str
    bases: list[str]
    start_line: int
    end_line: int
    methods: list[dict[str, Any]] = field(default_factory=list)
    attributes: list[str] = field(default_factory=list)
    docstring: str | None = None
    is_db_model: bool = False
    table_name: str | None = None
    columns: list[dict[str, Any]] = field(default_factory=list)
    foreign_keys: list[str] = field(default_factory=list)
    relationships: list[str] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)
    referenced_names: list[str] = field(default_factory=list)
    instantiations: list[str] = field(default_factory=list)
    stereotype: str | None = None


@dataclass
class ExtractedFunction:
    name: str
    signature: str
    start_line: int
    end_line: int
    is_async: bool = False
    decorators: list[str] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)
    referenced_names: list[str] = field(default_factory=list)
    instantiations: list[str] = field(default_factory=list)
    stereotype: str | None = None
    docstring: str | None = None
    owner_class: str | None = None


@dataclass
class ExtractedRoute:
    method: str
    path: str
    handler_name: str
    start_line: int
    end_line: int
    router_var: str | None = None
    response_model: str | None = None
    calls: list[str] = field(default_factory=list)
    referenced_names: list[str] = field(default_factory=list)
    instantiations: list[str] = field(default_factory=list)
    stereotype: str | None = None
    auth_dependencies: list[str] = field(default_factory=list)


@dataclass
class FileExtractionResult:
    file_path: str
    language: str
    line_count: int
    extraction_method: str
    parsed_ok: bool = True
    parse_error: str | None = None
    docstring: str | None = None
    imports: list[ExtractedImport] = field(default_factory=list)
    classes: list[ExtractedClass] = field(default_factory=list)
    functions: list[ExtractedFunction] = field(default_factory=list)
    routes: list[ExtractedRoute] = field(default_factory=list)
    db_entities: list[dict[str, Any]] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    deployment_services: list[dict[str, Any]] = field(default_factory=list)
    # Developer-grade architectural evidence (additive fields with safe defaults)
    entry_points: list[dict[str, Any]] = field(default_factory=list)
    router_includes: list[dict[str, Any]] = field(default_factory=list)
    auth_dependencies: list[str] = field(default_factory=list)
    background_tasks: list[dict[str, Any]] = field(default_factory=list)
    db_operations: list[dict[str, Any]] = field(default_factory=list)
    external_integrations: list[dict[str, Any]] = field(default_factory=list)
    config_entities: list[dict[str, Any]] = field(default_factory=list)
    instantiations: list[str] = field(default_factory=list)


_LANGUAGE_BY_EXT = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".sql": "sql",
    ".prisma": "prisma",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".json": "json",
    ".toml": "toml",
    ".md": "markdown",
}

_KNOWN_EXTERNAL_INTEGRATIONS = {
    "fastapi": ("web_framework", "FastAPI Web Framework"),
    "flask": ("web_framework", "Flask Web Framework"),
    "starlette": ("web_framework", "Starlette ASGI"),
    "uvicorn": ("runtime", "Uvicorn ASGI Server"),
    "sqlalchemy": ("database_orm", "SQLAlchemy ORM"),
    "sqlite3": ("database", "SQLite Database"),
    "psycopg2": ("database", "PostgreSQL Driver"),
    "asyncpg": ("database", "PostgreSQL Async Driver"),
    "redis": ("cache_queue", "Redis Cache/Queue"),
    "celery": ("worker_queue", "Celery Task Queue"),
    "qdrant_client": ("vector_db", "Qdrant Vector Database"),
    "fastembed": ("embedding_model", "FastEmbed Local Embeddings"),
    "google": ("llm_provider", "Google Gemini LLM API"),
    "google.genai": ("llm_provider", "Google Gemini LLM API"),
    "ollama": ("llm_provider", "Ollama Local LLM"),
    "langchain": ("llm_framework", "LangChain"),
    "langgraph": ("agent_workflow", "LangGraph Agent Runtime"),
    "httpx": ("http_client", "HTTP Client / External API"),
    "aiohttp": ("http_client", "Async HTTP Client"),
    "requests": ("http_client", "HTTP Client"),
    "github": ("external_api", "GitHub REST API"),
    "subprocess": ("process_runner", "Subprocess Executor"),
    "child_process": ("process_runner", "Node Subprocess Executor"),
    "@modelcontextprotocol/sdk": ("protocol_server", "MCP Protocol SDK"),
    "mermaid": ("visualization", "Mermaid Diagram Engine"),
    "react": ("ui_framework", "React UI"),
    "express": ("web_framework", "Express HTTP Server"),
    "fastify": ("web_framework", "Fastify HTTP Server"),
    "org.springframework.web": ("web_framework", "Spring Web MVC"),
    "org.springframework.boot": ("web_framework", "Spring Boot"),
    "org.springframework.data.jpa": ("database_orm", "Spring Data JPA"),
    "jakarta.persistence": ("database_orm", "JPA Persistence"),
    "javax.persistence": ("database_orm", "JPA Persistence"),
    "org.springframework.data.mongodb": ("database", "MongoDB Spring Data"),
    "org.springframework.data.redis": ("cache_queue", "Redis Cache"),
    "redis.clients": ("cache_queue", "Redis Cache"),
    "org.springframework.kafka": ("worker_queue", "Apache Kafka"),
    "org.springframework.amqp": ("worker_queue", "RabbitMQ AMQP"),
    "org.springframework.security": ("auth_provider", "Spring Security"),
    "org.springframework.cloud.openfeign": ("http_client", "OpenFeign HTTP Client"),
    "org.springframework.web.client": ("http_client", "Spring RestTemplate"),
    "org.springframework.web.reactive.function.client": ("http_client", "Spring WebClient"),
}


def detect_language(file_path: str) -> str:
    name = Path(file_path).name.lower()
    if name == "dockerfile" or name.startswith("dockerfile."):
        return "dockerfile"
    if name == "requirements.txt" or (name.startswith("requirements") and name.endswith(".txt")):
        return "requirements"
    return _LANGUAGE_BY_EXT.get(Path(file_path).suffix.lower(), "text")


def _safe_unparse(node: ast.AST | None) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _decorator_calls(dec: ast.AST) -> tuple[str, str, list[str], str | None]:
    """Extracts (obj_name, attr_name, string_args, response_model) from a route decorator."""
    if not isinstance(dec, ast.Call):
        return "", "", [], None
    func = dec.func
    obj_name = ""
    attr_name = ""
    if isinstance(func, ast.Attribute):
        attr_name = func.attr
        if isinstance(func.value, ast.Name):
            obj_name = func.value.id
        elif isinstance(func.value, ast.Attribute):
            obj_name = func.value.attr
    str_args: list[str] = []
    for arg in dec.args:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            str_args.append(arg.value)
    response_model: str | None = None
    for kw in dec.keywords:
        if kw.arg == "path" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            str_args.insert(0, kw.value.value)
        elif kw.arg == "response_model":
            response_model = _safe_unparse(kw.value) or None
    return obj_name, attr_name, str_args, response_model


def _collect_calls_refs_and_details(
    node: ast.AST,
) -> tuple[list[str], list[str], list[str], list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Collects direct calls, symbol references, class instantiations, FastAPI/security dependencies,
    background task dispatches, and explicit ORM/SQL database read/write operations.
    """
    calls: list[str] = []
    refs: list[str] = []
    instantiations: list[str] = []
    auth_deps: list[str] = []
    bg_tasks: list[dict[str, Any]] = []
    db_ops: list[dict[str, Any]] = []
    local_var_types: dict[str, str] = {}

    for child in ast.walk(node):
        if isinstance(child, ast.Assign) and isinstance(child.value, ast.Call):
            if isinstance(child.value.func, ast.Name) and child.value.func.id[:1].isupper():
                for tgt in child.targets:
                    if isinstance(tgt, ast.Name):
                        local_var_types[tgt.id] = child.value.func.id

    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            fn_name = ""
            obj_name = ""
            if isinstance(child.func, ast.Name):
                fn_name = child.func.id
                calls.append(fn_name)
                if fn_name and fn_name[0].isupper():
                    instantiations.append(fn_name)
            elif isinstance(child.func, ast.Attribute):
                fn_name = child.func.attr
                calls.append(fn_name)
                if isinstance(child.func.value, ast.Name):
                    obj_name = child.func.value.id
                    refs.append(obj_name)
                    calls.append(f"{obj_name}.{fn_name}")
                elif isinstance(child.func.value, ast.Attribute):
                    obj_name = child.func.value.attr
                    refs.append(obj_name)

            ln = getattr(child, "lineno", 1)

            # FastAPI Depends(...) / Security(...) / ownership helpers
            if fn_name in ("Depends", "Security") and child.args:
                dep_target = _safe_unparse(child.args[0])
                if dep_target:
                    auth_deps.append(dep_target)
            elif fn_name in ("get_current_user", "get_owned_repository", "verify_password", "create_access_token"):
                auth_deps.append(fn_name)

            # Background task enqueueing / scheduling
            if fn_name in ("add_task", "create_task", "delay", "apply_async", "schedule_outbox_drain", "enqueue_repo_delete", "enqueue_file_upsert"):
                target_sym = _safe_unparse(child.args[0]) if child.args else fn_name
                bg_tasks.append({"kind": fn_name, "target": target_sym, "line": ln})

            # Explicit SQLAlchemy / DB read & write operations
            if fn_name in ("query", "select", "get") and child.args:
                for arg in child.args:
                    tgt = _safe_unparse(arg)
                    if tgt and tgt[0].isupper():
                        db_ops.append({"op": "reads_from", "model": tgt.split(".")[0], "line": ln, "via": fn_name})
            elif fn_name in ("add", "add_all", "delete", "merge") and child.args:
                arg0 = child.args[0]
                model_hint = ""
                if isinstance(arg0, ast.Call) and isinstance(arg0.func, ast.Name):
                    model_hint = arg0.func.id
                elif isinstance(arg0, ast.Name):
                    model_hint = local_var_types.get(arg0.id, arg0.id)
                if model_hint:
                    db_ops.append({"op": "writes_to", "model": model_hint, "line": ln, "via": fn_name})
            elif fn_name in ("insert", "update") and child.args:
                tgt = _safe_unparse(child.args[0])
                if tgt and tgt[0].isupper():
                    db_ops.append({"op": "writes_to", "model": tgt.split(".")[0], "line": ln, "via": fn_name})

        elif isinstance(child, ast.Name):
            refs.append(child.id)
        elif isinstance(child, ast.Constant) and isinstance(child.value, str):
            txt = child.value
            for m in re.finditer(r"\bSELECT\b[\s\S]{1,120}?\bFROM\s+([A-Za-z_][A-Za-z0-9_]*)", txt, re.IGNORECASE):
                db_ops.append({"op": "reads_from", "model": m.group(1), "line": getattr(child, "lineno", 1), "via": "sql"})
            for m in re.finditer(r"\b(?:INSERT\s+INTO|UPDATE|DELETE\s+FROM)\s+([A-Za-z_][A-Za-z0-9_]*)", txt, re.IGNORECASE):
                db_ops.append({"op": "writes_to", "model": m.group(1), "line": getattr(child, "lineno", 1), "via": "sql"})

    return (
        list(dict.fromkeys(calls))[:50],
        list(dict.fromkeys(refs))[:80],
        list(dict.fromkeys(instantiations))[:35],
        list(dict.fromkeys(auth_deps))[:20],
        bg_tasks[:20],
        db_ops[:30],
    )


def _extract_python(file_path: str, content: str) -> FileExtractionResult:
    lines = content.splitlines()
    res = FileExtractionResult(
        file_path=file_path,
        language="python",
        line_count=len(lines),
        extraction_method="python_ast",
    )
    try:
        tree = ast.parse(content)
    except SyntaxError as exc:
        res.parsed_ok = False
        res.parse_error = f"SyntaxError at line {exc.lineno}: {exc.msg}"
        return res

    res.docstring = ast.get_docstring(tree)
    router_prefix = ""
    all_auth: list[str] = []
    all_inst: list[str] = []

    for stmt in tree.body:
        # Top-level FastAPI/Flask/Router/Server initialization & `include_router`
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
            fn_name = ""
            if isinstance(stmt.value.func, ast.Name):
                fn_name = stmt.value.func.id
            elif isinstance(stmt.value.func, ast.Attribute):
                fn_name = stmt.value.func.attr
            if fn_name in ("APIRouter", "Blueprint"):
                for kw in stmt.value.keywords:
                    if kw.arg in ("prefix", "url_prefix") and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        router_prefix = kw.value.value
            elif fn_name in ("FastAPI", "Flask", "Server"):
                res.entry_points.append({"name": fn_name, "kind": "app_factory", "line": stmt.lineno})

        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            if isinstance(call.func, ast.Attribute) and call.func.attr == "include_router" and call.args:
                res.router_includes.append({
                    "target": _safe_unparse(call.args[0]),
                    "line": stmt.lineno,
                })
            elif isinstance(call.func, ast.Attribute) and call.func.attr == "run" and isinstance(call.func.value, ast.Name):
                if call.func.value.id == "uvicorn":
                    res.entry_points.append({"name": "uvicorn.run", "kind": "asgi_server", "line": stmt.lineno})

        elif isinstance(stmt, ast.If) and "__main__" in _safe_unparse(stmt.test):
            res.entry_points.append({"name": "__main__", "kind": "script_entrypoint", "line": stmt.lineno})

        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                res.imports.append(
                    ExtractedImport(module=alias.name, names=[], line=stmt.lineno, is_relative=False, level=0)
                )
                root_mod = alias.name.split(".")[0].lower()
                for key, (kind, label) in _KNOWN_EXTERNAL_INTEGRATIONS.items():
                    if alias.name.lower().startswith(key) or root_mod == key:
                        res.external_integrations.append({"name": label, "package": key, "kind": kind, "line": stmt.lineno})
        elif isinstance(stmt, ast.ImportFrom):
            mod = stmt.module or ""
            names = [a.name for a in stmt.names if a.name != "*"]
            res.imports.append(
                ExtractedImport(
                    module=mod,
                    names=names,
                    line=stmt.lineno,
                    is_relative=(stmt.level > 0),
                    level=stmt.level,
                )
            )
            mod_low = mod.lower()
            for key, (kind, label) in _KNOWN_EXTERNAL_INTEGRATIONS.items():
                if mod_low == key or mod_low.startswith(key + "."):
                    res.external_integrations.append({"name": label, "package": key, "kind": kind, "line": stmt.lineno})

        elif isinstance(stmt, ast.ClassDef):
            bases = [_safe_unparse(b) for b in stmt.bases if _safe_unparse(b)]
            cls_attrs: list[str] = []
            cls_methods: list[dict[str, Any]] = []
            columns: list[dict[str, Any]] = []
            fks: list[str] = []
            rels: list[str] = []
            cls_calls: list[str] = []
            cls_refs: list[str] = []
            cls_inst: list[str] = []
            table_name: str | None = None

            if any("BaseSettings" in b for b in bases):
                res.config_entities.append({"name": stmt.name, "line": stmt.lineno, "kind": "settings"})

            for item in stmt.body:
                if isinstance(item, ast.Assign):
                    for tgt in item.targets:
                        if isinstance(tgt, ast.Name):
                            attr_name = tgt.id
                            cls_attrs.append(attr_name)
                            if attr_name == "__tablename__" and isinstance(item.value, ast.Constant) and isinstance(item.value.value, str):
                                table_name = item.value.value
                            elif isinstance(item.value, ast.Call):
                                call_txt = _safe_unparse(item.value)
                                if "Column(" in call_txt or "mapped_column(" in call_txt:
                                    col_type = _safe_unparse(item.value.args[0]) if item.value.args else "Column"
                                    pk = any(k.arg == "primary_key" and isinstance(k.value, ast.Constant) and k.value.value is True for k in item.value.keywords)
                                    columns.append({"name": attr_name, "type": col_type, "primary_key": pk})
                                    for fk_match in re.findall(r"ForeignKey\(\s*['\"]([^'\"]+)['\"]", call_txt):
                                        fks.append(fk_match)
                                elif "relationship(" in call_txt and item.value.args and isinstance(item.value.args[0], ast.Constant):
                                    rels.append(str(item.value.args[0].value))
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    cls_attrs.append(item.target.id)
                elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args_str = ", ".join(
                        f"{a.arg}: {_safe_unparse(a.annotation)}" if a.annotation else a.arg
                        for a in item.args.args
                    )
                    ret = f" -> {_safe_unparse(item.returns)}" if item.returns else ""
                    sig = f"{'async ' if isinstance(item, ast.AsyncFunctionDef) else ''}def {item.name}({args_str}){ret}"
                    calls, refs, insts, adeps, bgt, dbops = _collect_calls_refs_and_details(item)
                    cls_calls.extend(calls)
                    cls_refs.extend(refs)
                    cls_inst.extend(insts)
                    all_auth.extend(adeps)
                    all_inst.extend(insts)
                    res.background_tasks.extend(bgt)
                    res.db_operations.extend(dbops)
                    cls_methods.append({
                        "name": item.name,
                        "signature": sig,
                        "start_line": item.lineno,
                        "end_line": getattr(item, "end_lineno", item.lineno),
                    })
                    res.functions.append(
                        ExtractedFunction(
                            name=f"{stmt.name}.{item.name}",
                            signature=sig,
                            start_line=item.lineno,
                            end_line=getattr(item, "end_lineno", item.lineno),
                            is_async=isinstance(item, ast.AsyncFunctionDef),
                            decorators=[_safe_unparse(d) for d in item.decorator_list if _safe_unparse(d)],
                            calls=calls,
                            referenced_names=refs,
                            instantiations=insts,
                            docstring=ast.get_docstring(item),
                            owner_class=stmt.name,
                        )
                    )

            is_db = bool(
                table_name
                or columns
                or any(b in ("Base", "DeclarativeBase", "db.Model", "SQLModel") for b in bases)
            )
            ext_cls = ExtractedClass(
                name=stmt.name,
                bases=bases,
                start_line=stmt.lineno,
                end_line=getattr(stmt, "end_lineno", stmt.lineno),
                methods=cls_methods,
                attributes=cls_attrs[:30],
                docstring=ast.get_docstring(stmt),
                is_db_model=is_db,
                table_name=table_name,
                columns=columns,
                foreign_keys=fks,
                relationships=rels,
                calls=list(dict.fromkeys(cls_calls))[:40],
                referenced_names=list(dict.fromkeys(cls_refs))[:50],
                instantiations=list(dict.fromkeys(cls_inst))[:25],
            )
            res.classes.append(ext_cls)
            if is_db:
                res.db_entities.append({
                    "name": stmt.name,
                    "table_name": table_name or stmt.name.lower(),
                    "start_line": stmt.lineno,
                    "end_line": getattr(stmt, "end_lineno", stmt.lineno),
                    "columns": columns,
                    "foreign_keys": fks,
                    "relationships": rels,
                })

        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args_str = ", ".join(
                f"{a.arg}: {_safe_unparse(a.annotation)}" if a.annotation else a.arg
                for a in stmt.args.args
            )
            ret = f" -> {_safe_unparse(stmt.returns)}" if stmt.returns else ""
            sig = f"{'async ' if isinstance(stmt, ast.AsyncFunctionDef) else ''}def {stmt.name}({args_str}){ret}"
            calls, refs, insts, adeps, bgt, dbops = _collect_calls_refs_and_details(stmt)
            all_auth.extend(adeps)
            all_inst.extend(insts)
            res.background_tasks.extend(bgt)
            res.db_operations.extend(dbops)

            decs = [_safe_unparse(d) for d in stmt.decorator_list if _safe_unparse(d)]
            if any("lifespan" in stmt.name.lower() or "task" in d.lower() for d in decs):
                res.entry_points.append({"name": stmt.name, "kind": "lifecycle_or_worker", "line": stmt.lineno})

            res.functions.append(
                ExtractedFunction(
                    name=stmt.name,
                    signature=sig,
                    start_line=stmt.lineno,
                    end_line=getattr(stmt, "end_lineno", stmt.lineno),
                    is_async=isinstance(stmt, ast.AsyncFunctionDef),
                    decorators=decs,
                    calls=calls,
                    referenced_names=refs,
                    instantiations=insts,
                    docstring=ast.get_docstring(stmt),
                )
            )
            for dec in stmt.decorator_list:
                obj_name, attr_name, str_args, resp_model = _decorator_calls(dec)
                http_methods = {"get", "post", "put", "patch", "delete", "options", "head", "route", "api_route"}
                if attr_name.lower() in http_methods:
                    sub_path = str_args[0] if str_args else ""
                    full_path = f"{router_prefix.rstrip('/')}/{sub_path.lstrip('/')}".rstrip("/") or "/"
                    if not full_path.startswith("/"):
                        full_path = "/" + full_path
                    method_label = "ROUTE" if attr_name.lower() in ("route", "api_route") else attr_name.upper()
                    res.routes.append(
                        ExtractedRoute(
                            method=method_label,
                            path=full_path,
                            handler_name=stmt.name,
                            start_line=stmt.lineno,
                            end_line=getattr(stmt, "end_lineno", stmt.lineno),
                            router_var=obj_name or None,
                            response_model=resp_model,
                            calls=calls,
                            referenced_names=refs,
                            instantiations=insts,
                            auth_dependencies=adeps,
                        )
                    )

    res.auth_dependencies = list(dict.fromkeys(all_auth))[:25]
    res.instantiations = list(dict.fromkeys(all_inst))[:35]
    return res


def _extract_ts_js(file_path: str, content: str, language: str) -> FileExtractionResult:
    lines = content.splitlines()
    res = FileExtractionResult(
        file_path=file_path,
        language=language,
        line_count=len(lines),
        extraction_method="ts_js_structural",
    )

    # 1. Multi-line and single-line ES module imports: `import { A, B } from "./path"`
    import_pattern = re.compile(
        r"import\s+(?:type\s+)?(?:(\*\s+as\s+[A-Za-z_][A-Za-z0-9_]*)|\{([^}]*)\}|([A-Za-z_][A-Za-z0-9_]*))?\s*(?:,\s*\{([^}]*)\})?\s*from\s*['\"]([^'\"]+)['\"]",
        re.MULTILINE | re.DOTALL,
    )
    for m in import_pattern.finditer(content):
        mod = m.group(5)
        ln = content[: m.start()].count("\n") + 1
        names_raw = ",".join(filter(None, [m.group(2), m.group(3), m.group(4)]))
        names = [
            part.strip().split(" as ")[0].strip()
            for part in names_raw.split(",")
            if part.strip()
        ]
        res.imports.append(
            ExtractedImport(module=mod, names=names[:25], line=ln, is_relative=mod.startswith("."), level=0)
        )
        mod_low = mod.lower()
        for key, (kind, label) in _KNOWN_EXTERNAL_INTEGRATIONS.items():
            if mod_low == key or mod_low.startswith(key + "/"):
                res.external_integrations.append({"name": label, "package": key, "kind": kind, "line": ln})

    # Side-effect imports & require(...)
    for idx, line in enumerate(lines, 1):
        m_side = re.match(r"^\s*import\s+['\"]([^'\"]+)['\"]", line)
        if m_side:
            mod = m_side.group(1)
            res.imports.append(ExtractedImport(module=mod, names=[], line=idx, is_relative=mod.startswith("."), level=0))
        m_req = re.search(r"\brequire\(\s*['\"]([^'\"]+)['\"]\s*\)", line)
        if m_req:
            mod = m_req.group(1)
            res.imports.append(ExtractedImport(module=mod, names=[], line=idx, is_relative=mod.startswith("."), level=0))

    # 2. Instantiations `new Foo(...)`, function calls, DB/process/MCP/HTTP integrations
    all_inst: list[str] = []
    all_calls: list[str] = []
    for m_new in re.finditer(r"\bnew\s+([A-Z][A-Za-z0-9_]*)\s*\(", content):
        all_inst.append(m_new.group(1))
    for m_call in re.finditer(r"\b([a-zA-Z_][A-Za-z0-9_]*)\s*\(", content):
        fn = m_call.group(1)
        if fn not in ("if", "for", "while", "switch", "catch", "return", "typeof", "async", "function", "new", "import"):
            all_calls.append(fn)

    all_inst_unique = list(dict.fromkeys(all_inst))[:35]
    all_calls_unique = list(dict.fromkeys(all_calls))[:45]
    res.instantiations = all_inst_unique

    if any(tok in content for tok in ("spawn(", "execFile(", "execFileSync", "exec(", "child_process")):
        res.external_integrations.append({"name": "Subprocess / External Binary", "package": "child_process", "kind": "process_runner", "line": 1})
    if any(tok in content for tok in ("fetch(", "axios.", "request(")):
        res.external_integrations.append({"name": "HTTP Client / API", "package": "http", "kind": "http_client", "line": 1})
    if "Server(" in content and "mcp" in file_path.lower():
        res.entry_points.append({"name": "MCP Server", "kind": "protocol_entrypoint", "line": 1})

    # 3. Classes, methods, functions, and HTTP routes
    for idx, line in enumerate(lines, 1):
        m_cls = re.match(
            r"^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s+extends\s+([A-Za-z0-9_.]+))?(?:\s+implements\s+([A-Za-z0-9_.,\s]+))?",
            line,
        )
        if m_cls:
            cls_name = m_cls.group(1)
            bases = [b for b in [m_cls.group(2)] if b]
            # Extract class body methods & calls inside next ~120 lines until matching brace depth
            methods: list[dict[str, Any]] = []
            cls_body_refs: list[str] = []
            depth = 0
            started = False
            end_ln = idx
            for j in range(idx - 1, min(len(lines), idx + 180)):
                ln_txt = lines[j]
                depth += ln_txt.count("{") - ln_txt.count("}")
                if "{" in ln_txt:
                    started = True
                if j > idx - 1:
                    m_meth = re.match(r"^\s*(?:public|private|protected|async|static|\s)*([a-zA-Z_][A-Za-z0-9_]*)\s*\([^)]*\)\s*(?::[^{]+)?\{", ln_txt)
                    if m_meth and m_meth.group(1) not in ("if", "for", "while", "switch", "catch"):
                        methods.append({"name": m_meth.group(1), "start_line": j + 1, "end_line": j + 1})
                    for m_ref in re.finditer(r"\b(?:new\s+)?([A-Z][A-Za-z0-9_]*)\b", ln_txt):
                        cls_body_refs.append(m_ref.group(1))
                end_ln = j + 1
                if started and depth <= 0:
                    break
            res.classes.append(
                ExtractedClass(
                    name=cls_name,
                    bases=bases,
                    start_line=idx,
                    end_line=end_ln,
                    methods=methods[:25],
                    calls=all_calls_unique[:20],
                    referenced_names=list(dict.fromkeys(cls_body_refs))[:30],
                    instantiations=all_inst_unique[:20],
                )
            )

        m_fn = re.match(r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)", line)
        if m_fn:
            fn_name = m_fn.group(1)
            if fn_name in ("main", "bootstrap", "startServer", "createApp"):
                res.entry_points.append({"name": fn_name, "kind": "app_entrypoint", "line": idx})
            res.functions.append(
                ExtractedFunction(
                    name=fn_name,
                    signature=f"function {fn_name}({m_fn.group(2).strip()})",
                    start_line=idx,
                    end_line=min(len(lines), idx + 25),
                    is_async="async " in line,
                    calls=all_calls_unique[:15],
                    instantiations=all_inst_unique[:15],
                )
            )
        else:
            m_const_fn = re.match(r"^\s*export\s+const\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=]+)?=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_][A-Za-z0-9_]*|React\.FC)", line)
            if m_const_fn:
                res.functions.append(
                    ExtractedFunction(
                        name=m_const_fn.group(1),
                        signature=line.strip()[:140],
                        start_line=idx,
                        end_line=min(len(lines), idx + 20),
                        is_async="async " in line,
                        calls=all_calls_unique[:15],
                        instantiations=all_inst_unique[:15],
                    )
                )

        m_route = re.search(r"\b(router|app|fastify|hono)\.(get|post|put|patch|delete)\(\s*['\"`]([^'\"`]+)['\"`](?:\s*,\s*([A-Za-z0-9_.]+))?", line)
        if m_route:
            handler = m_route.group(4) or f"{m_route.group(1)}.{m_route.group(2)}"
            res.routes.append(
                ExtractedRoute(
                    method=m_route.group(2).upper(),
                    path=m_route.group(3),
                    handler_name=handler,
                    start_line=idx,
                    end_line=idx,
                    router_var=m_route.group(1),
                    calls=all_calls_unique[:15],
                    instantiations=all_inst_unique[:15],
                )
            )

    return res


def _extract_sql_or_prisma(file_path: str, content: str, language: str) -> FileExtractionResult:
    lines = content.splitlines()
    res = FileExtractionResult(
        file_path=file_path,
        language=language,
        line_count=len(lines),
        extraction_method=f"{language}_structural",
    )
    if language == "sql":
        for m in re.finditer(r"CREATE\s+TABLE(?:\s+IF\s+NOT\s+EXISTS)?\s+[`'\"]?([A-Za-z0-9_]+)[`'\"]?\s*\((.*?)\);", content, re.IGNORECASE | re.DOTALL):
            tbl = m.group(1)
            body = m.group(2)
            s_line = content[: m.start()].count("\n") + 1
            e_line = content[: m.end()].count("\n") + 1
            fks = re.findall(r"REFERENCES\s+[`'\"]?([A-Za-z0-9_]+)[`'\"]?", body, re.IGNORECASE)
            cols = []
            for raw_col in body.splitlines():
                cm = re.match(r"^\s*[`'\"]?([A-Za-z_][A-Za-z0-9_]*)[`'\"]?\s+([A-Z0-9_()]+)", raw_col.strip())
                if cm and cm.group(1).upper() not in ("PRIMARY", "FOREIGN", "CONSTRAINT", "UNIQUE", "INDEX"):
                    cols.append({"name": cm.group(1), "type": cm.group(2), "primary_key": "PRIMARY KEY" in raw_col.upper()})
            res.db_entities.append({
                "name": tbl,
                "table_name": tbl,
                "start_line": s_line,
                "end_line": e_line,
                "columns": cols,
                "foreign_keys": [f"{fk}.id" for fk in fks],
                "relationships": [],
            })
    elif language == "prisma":
        for m in re.finditer(r"model\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{([^}]*)\}", content):
            name = m.group(1)
            body = m.group(2)
            s_line = content[: m.start()].count("\n") + 1
            e_line = content[: m.end()].count("\n") + 1
            cols = []
            for ln in body.splitlines():
                cm = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z0-9_?\[\]]+)", ln)
                if cm:
                    cols.append({"name": cm.group(1), "type": cm.group(2), "primary_key": "@id" in ln})
            res.db_entities.append({
                "name": name,
                "table_name": name,
                "start_line": s_line,
                "end_line": e_line,
                "columns": cols,
                "foreign_keys": [],
                "relationships": [],
            })
    return res


def _extract_config_or_manifest(file_path: str, content: str, language: str) -> FileExtractionResult:
    lines = content.splitlines()
    res = FileExtractionResult(
        file_path=file_path,
        language=language,
        line_count=len(lines),
        extraction_method="config_parser",
    )
    fname = Path(file_path).name.lower()
    if fname == "package.json":
        try:
            data = json.loads(content)
            deps = list((data.get("dependencies") or {}).keys()) + list((data.get("devDependencies") or {}).keys())
            res.dependencies = deps[:60]
            for pkg in res.dependencies:
                pkg_low = pkg.lower()
                for key, (kind, label) in _KNOWN_EXTERNAL_INTEGRATIONS.items():
                    if pkg_low == key or pkg_low.startswith(key + "/"):
                        res.external_integrations.append({"name": label, "package": key, "kind": kind, "line": 1})
        except Exception as exc:
            res.parsed_ok = False
            res.parse_error = f"JSON parse error: {exc}"
    elif language == "requirements":
        deps = []
        for idx, ln in enumerate(lines, 1):
            clean = ln.strip().split("#")[0].strip()
            if clean:
                pkg = re.split(r"[=<>!~\[]", clean, maxsplit=1)[0].strip()
                if pkg:
                    deps.append(pkg)
                    pkg_low = pkg.lower().replace("-", "_")
                    for key, (kind, label) in _KNOWN_EXTERNAL_INTEGRATIONS.items():
                        if pkg_low == key:
                            res.external_integrations.append({"name": label, "package": key, "kind": kind, "line": idx})
        res.dependencies = deps[:60]
    elif "docker-compose" in fname:
        in_services = False
        current_svc: dict[str, Any] | None = None
        in_depends = False
        for idx, ln in enumerate(lines, 1):
            if re.match(r"^services:\s*$", ln):
                in_services = True
                continue
            if in_services:
                if re.match(r"^[a-zA-Z0-9_-]+:\s*$", ln):
                    in_services = False
                    current_svc = None
                    continue
                m_svc = re.match(r"^  ([a-zA-Z0-9_-]+):\s*$", ln)
                if m_svc:
                    current_svc = {"name": m_svc.group(1), "line": idx, "depends_on": [], "image": None}
                    res.deployment_services.append(current_svc)
                    in_depends = False
                    continue
                if current_svc is not None:
                    m_img = re.match(r"^\s{4}image:\s*(\S+)", ln)
                    if m_img:
                        current_svc["image"] = m_img.group(1)
                    if re.match(r"^\s{4}depends_on:\s*$", ln):
                        in_depends = True
                        continue
                    if in_depends:
                        m_dep = re.match(r"^\s{6}-\s*([a-zA-Z0-9_-]+)", ln) or re.match(r"^\s{6}([a-zA-Z0-9_-]+):", ln)
                        if m_dep:
                            current_svc["depends_on"].append(m_dep.group(1))
                        elif re.match(r"^\s{4}[a-zA-Z]", ln):
                            in_depends = False
    elif language == "dockerfile":
        for idx, ln in enumerate(lines, 1):
            if re.match(r"^\s*(?:CMD|ENTRYPOINT)\b", ln):
                res.entry_points.append({"name": ln.strip()[:80], "kind": "container_entrypoint", "line": idx})
    return res


_JAVA_BUILTIN_TYPES = {
    "String", "Integer", "Long", "Double", "Float", "Boolean", "Byte", "Short", "Character",
    "Object", "Void", "List", "ArrayList", "LinkedList", "Map", "HashMap", "LinkedHashMap",
    "Set", "HashSet", "Collection", "Iterable", "Optional", "Stream", "ResponseEntity",
    "HttpStatus", "HttpHeaders", "Pageable", "Page", "Sort", "BigDecimal", "BigInteger",
    "Date", "LocalDate", "LocalDateTime", "Instant", "ZonedDateTime", "UUID", "Exception",
    "RuntimeException", "Throwable", "Override", "SuppressWarnings", "Deprecated",
    "GeneratedValue", "GenerationType", "FetchType", "CascadeType", "RequestMethod",
    "Autowired", "Service", "Repository", "Controller", "RestController", "Component",
    "Configuration", "Bean", "Entity", "Table", "Document", "Column", "Id", "JoinColumn",
    "ManyToOne", "OneToMany", "OneToOne", "ManyToMany", "RequestMapping", "GetMapping",
    "PostMapping", "PutMapping", "DeleteMapping", "PatchMapping", "PathVariable",
    "RequestBody", "RequestParam", "Valid", "Data", "Getter", "Setter", "Builder",
    "NoArgsConstructor", "AllArgsConstructor", "Slf4j", "RequiredArgsConstructor",
}

_SPRING_MAPPING_HTTP = {
    "GetMapping": "GET",
    "PostMapping": "POST",
    "PutMapping": "PUT",
    "DeleteMapping": "DELETE",
    "PatchMapping": "PATCH",
}


def _extract_spring_path(annotation_line: str) -> str:
    m_val = re.search(r'(?:value|path)\s*=\s*["\']([^"\']*)["\']', annotation_line)
    if m_val:
        return m_val.group(1)
    m_pos = re.search(r'@\w+Mapping\(\s*["\']([^"\']*)["\']', annotation_line)
    if m_pos:
        return m_pos.group(1)
    return ""


def _join_route_paths(base_path: str, sub_path: str) -> str:
    base = (base_path or "").strip()
    sub = (sub_path or "").strip()
    if not base and not sub:
        return "/"
    if not base:
        return sub if sub.startswith("/") else "/" + sub
    if not sub:
        return base if base.startswith("/") else "/" + base
    return ("/" + base.strip("/") + "/" + sub.strip("/")).replace("//", "/")


def _extract_java(file_path: str, content: str) -> FileExtractionResult:
    """Extract classes, interfaces, Spring routes, JPA/Mongo entities, injections, and call links from Java."""
    lines = content.splitlines()
    res = FileExtractionResult(
        file_path=file_path,
        language="java",
        line_count=len(lines),
        extraction_method="java_structural",
    )

    all_inst: list[str] = []
    all_auth: list[str] = []
    seen_ext_pkgs: set[str] = set()

    for idx, line in enumerate(lines, 1):
        m_imp = re.match(r"^\s*import\s+(?:static\s+)?([A-Za-z0-9_.*]+)\s*;", line)
        if m_imp:
            mod = m_imp.group(1)
            cls_tok = mod.rsplit(".", 1)[-1]
            names = [] if cls_tok == "*" else [cls_tok]
            res.imports.append(ExtractedImport(module=mod, names=names, line=idx, is_relative=False, level=0))
            mod_low = mod.lower()
            for key, (kind, label) in _KNOWN_EXTERNAL_INTEGRATIONS.items():
                if (mod_low == key or mod_low.startswith(key + ".")) and key not in seen_ext_pkgs:
                    seen_ext_pkgs.add(key)
                    res.external_integrations.append({"name": label, "package": key, "kind": kind, "line": idx})

    for m_new in re.finditer(r"\bnew\s+([A-Z][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\(", content):
        cls_inst = m_new.group(1)
        if cls_inst not in _JAVA_BUILTIN_TYPES:
            all_inst.append(cls_inst)

    if "SpringApplication.run(" in content or "@SpringBootApplication" in content:
        res.entry_points.append({"name": "SpringApplication.run", "kind": "app_entrypoint", "line": 1})
    if any(tok in content for tok in ("RestTemplate", "WebClient", "@FeignClient", "HttpClient")):
        if "http_client" not in seen_ext_pkgs:
            seen_ext_pkgs.add("http_client")
            res.external_integrations.append({"name": "HTTP Client / API", "package": "http_client", "kind": "http_client", "line": 1})
    if "kafkaTemplate.send(" in content or "@KafkaListener" in content:
        res.background_tasks.append({"target": "KafkaListener", "kind": "kafka_message", "line": 1})

    # Repository / DB operations like `orderRepository.save(...)` or `userRepo.findByEmail(...)`
    for idx, line in enumerate(lines, 1):
        for m_db in re.finditer(
            r"\b([a-zA-Z_][A-Za-z0-9_]*(?:Repo|Repository|Dao|Mapper))\.(save|saveAll|insert|update|delete|deleteById|deleteAll|find\w*|get\w*|count|exists\w*)\s*\(",
            line,
        ):
            var_name = m_db.group(1)
            method_nm = m_db.group(2)
            model_guess = re.sub(r"(?:Repository|Repo|Dao|Mapper)$", "", var_name, flags=re.IGNORECASE)
            if model_guess:
                op = "writes_to" if method_nm.startswith(("save", "insert", "update", "delete")) else "reads_from"
                res.db_operations.append({"op": op, "model": model_guess, "via": f"{var_name}.{method_nm}", "line": idx})

    # Parse top-level / nested classes, interfaces, enums, records with annotation lookback
    pending_anns: list[str] = []
    idx = 0
    total = len(lines)
    while idx < total:
        line = lines[idx]
        stripped = line.strip()
        if not stripped or stripped.startswith("//") or stripped.startswith("/*") or stripped.startswith("*"):
            idx += 1
            continue
        if stripped.startswith("@"):
            pending_anns.append(stripped)
            idx += 1
            continue

        m_cls = re.match(
            r"^\s*(?:public|protected|private)?\s*(?:abstract|final|static)?\s*(class|interface|enum|record)\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*<[^>]+>)?(?:\s+extends\s+([A-Za-z0-9_.,\s<>]+?))?(?:\s+implements\s+([A-Za-z0-9_.,\s<>]+?))?\s*(?:\{|$)",
            line,
        )
        if not m_cls:
            pending_anns.clear()
            idx += 1
            continue

        kind_kw = m_cls.group(1)
        cls_name = m_cls.group(2)
        ext_raw = m_cls.group(3) or ""
        imp_raw = m_cls.group(4) or ""
        bases: list[str] = []
        for raw_list in (ext_raw, imp_raw):
            for part in raw_list.split(","):
                clean_b = re.sub(r"<.*?>", "", part).strip()
                if clean_b and clean_b not in _JAVA_BUILTIN_TYPES:
                    bases.append(clean_b)

        ann_joined = " ".join(pending_anns)
        is_controller = "@RestController" in ann_joined or "@Controller" in ann_joined
        is_service = "@Service" in ann_joined
        is_repo = "@Repository" in ann_joined or any("Repository" in b for b in bases)
        is_entity = "@Entity" in ann_joined or "@Document" in ann_joined or "@Table" in ann_joined
        is_config = "@Configuration" in ann_joined
        is_boot_app = "@SpringBootApplication" in ann_joined

        stereotype = (
            "Interface"
            if kind_kw == "interface"
            else "Entity"
            if is_entity
            else "Controller"
            if is_controller
            else "Repository"
            if is_repo
            else "Service"
            if is_service
            else "Config"
            if is_config
            else "Application"
            if is_boot_app
            else "Enum"
            if kind_kw == "enum"
            else None
        )
        if is_config:
            res.config_entities.append({"name": cls_name, "line": idx + 1})
        if is_boot_app:
            res.entry_points.append({"name": cls_name, "kind": "app_entrypoint", "line": idx + 1})

        class_base_path = ""
        for ann in pending_anns:
            if "@RequestMapping" in ann:
                class_base_path = _extract_spring_path(ann)
                break
        pending_anns.clear()

        # Walk class body with brace depth
        depth = 0
        started = False
        end_idx = idx
        body_anns: list[str] = []
        methods: list[dict[str, Any]] = []
        cls_attrs: list[str] = []
        cls_refs: list[str] = list(bases)
        entity_cols: list[dict[str, Any]] = []
        entity_fks: list[str] = []
        entity_rels: list[str] = []

        j = idx
        while j < total:
            bl = lines[j]
            bst = bl.strip()
            depth += bl.count("{") - bl.count("}")
            if "{" in bl:
                started = True
            if j > idx:
                if bst.startswith("@"):
                    body_anns.append(bst)
                elif not bst or bst.startswith("//") or bst.startswith("/*") or bst.startswith("*"):
                    pass
                else:
                    bann_joined = " ".join(body_anns)
                    # Field / dependency injection / JPA column
                    m_field = re.match(
                        r"^\s*(?:private|protected|public)?\s*(?:static\s+)?(?:final\s+)?([A-Za-z_][A-Za-z0-9_<>,.\s]*?)\s+([a-zA-Z_][A-Za-z0-9_]*)\s*(?:=[^;]+)?;",
                        bl,
                    )
                    if m_field and "(" not in bl.split("=", 1)[0]:
                        ftype_raw = m_field.group(1).strip()
                        fname = m_field.group(2).strip()
                        ftype_clean = re.sub(r"<.*?>", "", ftype_raw).strip().split(".")[-1]
                        cls_attrs.append(f"{fname}: {ftype_raw[:28]}")
                        for tok in re.findall(r"\b([A-Z][A-Za-z0-9_]*)\b", ftype_raw):
                            if tok not in _JAVA_BUILTIN_TYPES:
                                cls_refs.append(tok)
                        if is_entity:
                            is_pk = "@Id" in bann_joined
                            is_fk = "@ManyToOne" in bann_joined or "@OneToOne" in bann_joined or "@JoinColumn" in bann_joined
                            entity_cols.append({
                                "name": fname,
                                "type": ftype_clean,
                                "primary_key": is_pk,
                                "foreign_keys": [ftype_clean] if is_fk else [],
                            })
                            if is_fk and ftype_clean not in _JAVA_BUILTIN_TYPES:
                                entity_fks.append(f"{ftype_clean}.id")
                            if any(r in bann_joined for r in ("@ManyToOne", "@OneToMany", "@OneToOne", "@ManyToMany", "@DBRef")):
                                for tok in re.findall(r"\b([A-Z][A-Za-z0-9_]*)\b", ftype_raw):
                                    if tok not in _JAVA_BUILTIN_TYPES:
                                        entity_rels.append(tok)
                        body_anns.clear()
                    else:
                        # Method or constructor signature (only `;` declarations inside interfaces/abstract methods)
                        allow_semi = kind_kw == "interface" or "abstract " in bl
                        end_pat = r"(?:\{|;)" if allow_semi else r"\{"
                        m_meth = re.match(
                            rf"^\s*(?:(?:public|protected|private|static|final|abstract|synchronized|default)\s+)*([A-Za-z_][A-Za-z0-9_<>\[\],\s.?]*?)?\s*\b([a-zA-Z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*(?:throws\s+[^{{;]+)?{end_pat}",
                            bl,
                        )
                        ret_check = (m_meth.group(1) or "").strip() if m_meth else ""
                        invalid_ret = any(tok in ret_check for tok in ("return", "=", ".", "new "))
                        if m_meth and not invalid_ret and m_meth.group(2) not in ("if", "for", "while", "switch", "catch", "return", "new"):
                            ret_raw = (m_meth.group(1) or "").strip()
                            mname = m_meth.group(2)
                            params_raw = re.sub(r"@\w+(?:\([^)]*\))?\s*", "", m_meth.group(3)).strip()
                            ret_short = re.sub(r"\s+", "", ret_raw)[:28] if ret_raw else ""
                            sig_txt = f"{mname}({params_raw[:36]})" + (f" -> {ret_short}" if ret_short else "")
                            methods.append({
                                "name": mname,
                                "signature": sig_txt,
                                "return_type": ret_short,
                                "start_line": j + 1,
                                "end_line": j + 1,
                            })
                            for tok in re.findall(r"\b([A-Z][A-Za-z0-9_]*)\b", f"{ret_raw} {params_raw}"):
                                if tok not in _JAVA_BUILTIN_TYPES:
                                    cls_refs.append(tok)

                            # Spring Security / Auth annotations
                            if "@PreAuthorize" in bann_joined or "@Secured" in bann_joined:
                                all_auth.append("PreAuthorize")

                            # Scheduled / Async / Kafka background tasks
                            if "@Scheduled" in bann_joined or "@Async" in bann_joined or "@KafkaListener" in bann_joined:
                                res.background_tasks.append({"target": f"{cls_name}.{mname}", "kind": "spring_async", "line": j + 1})

                            # Spring MVC / REST route annotations
                            route_http: str | None = None
                            route_subpath = ""
                            for ann in body_anns:
                                for map_ann, http_verb in _SPRING_MAPPING_HTTP.items():
                                    if f"@{map_ann}" in ann:
                                        route_http = http_verb
                                        route_subpath = _extract_spring_path(ann)
                                        break
                                if route_http:
                                    break
                                if "@RequestMapping" in ann:
                                    route_subpath = _extract_spring_path(ann)
                                    m_rm = re.search(r"RequestMethod\.(GET|POST|PUT|DELETE|PATCH)", ann)
                                    route_http = m_rm.group(1) if m_rm else "GET"
                                    break

                            if route_http:
                                full_path = _join_route_paths(class_base_path, route_subpath)
                                res.routes.append(
                                    ExtractedRoute(
                                        method=route_http,
                                        path=full_path,
                                        handler_name=mname,
                                        start_line=j + 1,
                                        end_line=j + 1,
                                        router_var=cls_name,
                                        response_model=ret_short or None,
                                        referenced_names=list(dict.fromkeys(cls_refs))[:25],
                                        instantiations=all_inst[:20],
                                        auth_dependencies=["PreAuthorize"] if "@PreAuthorize" in bann_joined else [],
                                    )
                                )
                            body_anns.clear()
                        elif not bst.startswith("@"):
                            body_anns.clear()

            end_idx = j
            if started and depth <= 0:
                break
            j += 1

        # Extract table/collection name for JPA/Mongo entities
        table_name = cls_name.lower()
        m_tbl = re.search(r'@Table\([^)]*name\s*=\s*["\']([^"\']+)["\']', ann_joined)
        m_doc = re.search(r'@Document\([^)]*collection\s*=\s*["\']([^"\']+)["\']', ann_joined)
        if m_tbl:
            table_name = m_tbl.group(1)
        elif m_doc:
            table_name = m_doc.group(1)

        if is_entity:
            res.db_entities.append({
                "name": cls_name,
                "table_name": table_name,
                "start_line": idx + 1,
                "end_line": end_idx + 1,
                "columns": entity_cols[:20],
                "foreign_keys": list(dict.fromkeys(entity_fks)),
                "relationships": list(dict.fromkeys(entity_rels)),
            })

        res.classes.append(
            ExtractedClass(
                name=cls_name,
                bases=bases,
                start_line=idx + 1,
                end_line=end_idx + 1,
                methods=methods[:25],
                attributes=cls_attrs[:20],
                is_db_model=is_entity,
                table_name=table_name if is_entity else None,
                columns=entity_cols[:20] if is_entity else [],
                foreign_keys=list(dict.fromkeys(entity_fks)) if is_entity else [],
                relationships=list(dict.fromkeys(entity_rels)) if is_entity else [],
                referenced_names=list(dict.fromkeys(cls_refs))[:35],
                instantiations=all_inst[:25],
                stereotype=stereotype,
            )
        )
        idx = end_idx + 1

    res.auth_dependencies = list(dict.fromkeys(all_auth))[:20]
    res.instantiations = list(dict.fromkeys(all_inst))[:35]
    return res


def _extract_generic_code(file_path: str, content: str, language: str) -> FileExtractionResult:
    lines = content.splitlines()
    res = FileExtractionResult(
        file_path=file_path,
        language=language,
        line_count=len(lines),
        extraction_method="generic_structural",
    )
    for idx, line in enumerate(lines, 1):
        m_fn = re.match(r"^\s*(?:pub\s+)?(?:func|fn|def|public|private|protected)\s+([A-Za-z_][A-Za-z0-9_]*)", line)
        if m_fn:
            res.functions.append(
                ExtractedFunction(name=m_fn.group(1), signature=line.strip()[:120], start_line=idx, end_line=idx)
            )
    return res


def extract_file_architecture(file_path: str, content: str) -> FileExtractionResult:
    """
    Deterministically extracts structural symbols, API routes, DB entities, imports,
    call/DB/auth/worker/entrypoint evidence, and deployment/dependency metadata.
    """
    language = detect_language(file_path)
    if language == "python":
        return _extract_python(file_path, content)
    if language in ("typescript", "javascript"):
        return _extract_ts_js(file_path, content, language)
    if language == "java":
        return _extract_java(file_path, content)
    if language in ("sql", "prisma"):
        return _extract_sql_or_prisma(file_path, content, language)
    if language in ("json", "yaml", "requirements", "dockerfile", "toml"):
        return _extract_config_or_manifest(file_path, content, language)
    return _extract_generic_code(file_path, content, language)

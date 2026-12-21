"""
Static, version-aware repository symbol extraction and verification helpers.

Inspects indexed `CodeChunk` rows, retrieved evidence chunks, and reconstructed
`TargetFileBaseline` sources using Python's `ast` module (no external runtime imports
or code execution) to:
1. Build a repository symbol/export/class-member/deprecation index.
2. Verify symbol/API references in diagnosis/solution prose and target-method coverage.
3. Validate Python regression tests (`ast.parse`, repository-package imports, and
   known class attributes) without falsely rejecting dynamic Python patterns.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import re
from typing import Any

from sqlalchemy.orm import Session

from app.models.code_chunk import CodeChunk


@dataclass
class ClassSymbolInfo:
    name: str
    file_path: str
    bases: list[str] = field(default_factory=list)
    members: set[str] = field(default_factory=set)
    has_dynamic_getattr: bool = False
    is_complete: bool = False


@dataclass
class ModuleSymbolInfo:
    module_name: str
    file_path: str
    exports: set[str] = field(default_factory=set)
    reexports: dict[str, tuple[str, str]] = field(default_factory=dict)  # exported_name -> (target_mod, orig_name)
    defined_classes: set[str] = field(default_factory=set)
    defined_functions: set[str] = field(default_factory=set)
    defined_vars: set[str] = field(default_factory=set)
    has_dynamic_getattr: bool = False
    deprecated_aliases: dict[str, str] = field(default_factory=dict)  # alias -> replacement_hint
    is_parsed: bool = False


@dataclass
class RepoSymbolIndex:
    top_level_packages: set[str] = field(default_factory=set)
    modules: dict[str, ModuleSymbolInfo] = field(default_factory=dict)
    classes: dict[str, ClassSymbolInfo] = field(default_factory=dict)
    file_paths: set[str] = field(default_factory=set)
    all_symbols: set[str] = field(default_factory=set)

    def summarize_public_api(self, focus_files: list[str] | None = None, max_chars: int = 1800) -> str:
        """Formats a concise factual summary of indexed packages, classes, and deprecations."""
        lines: list[str] = []
        for pkg in sorted(self.top_level_packages):
            mod = self.modules.get(pkg)
            if mod and mod.exports:
                sample = sorted(mod.exports)[:28]
                lines.append(f"- `{pkg}` top-level exports: {', '.join(sample)}")

        seen_mods: set[str] = set()
        target_norms = {fp.replace("\\", "/").lstrip("/") for fp in (focus_files or []) if fp}
        for mod_name, minfo in sorted(self.modules.items()):
            is_focus = any(t in minfo.file_path or minfo.file_path in t for t in target_norms)
            if not is_focus and not minfo.deprecated_aliases and "globals" not in mod_name and "ctx" not in mod_name:
                continue
            if mod_name in seen_mods:
                continue
            seen_mods.add(mod_name)
            defs = sorted(minfo.defined_classes | minfo.defined_functions | minfo.defined_vars)[:18]
            if defs:
                lines.append(f"- `{mod_name}` ({minfo.file_path}) defines: {', '.join(defs)}")
            for alias, hint in sorted(minfo.deprecated_aliases.items()):
                lines.append(f"- Deprecated/merged in `{mod_name}`: `{alias}` -> {hint}")

        for cls_name, cinfo in sorted(self.classes.items()):
            if any(t in cinfo.file_path or cinfo.file_path in t for t in target_norms) or cls_name in ("AppContext", "Flask", "SessionInterface"):
                if cinfo.members:
                    mem_sample = sorted(m for m in cinfo.members if not m.startswith("__") or m in ("__enter__", "__exit__", "__init__"))[:18]
                    lines.append(f"- `{cls_name}` members ({cinfo.file_path}): {', '.join(mem_sample)}")

        out = "\n".join(lines)
        if len(out) > max_chars:
            return out[:max_chars].rstrip() + "\n... [API summary truncated]"
        return out


def _file_path_to_module(norm_fp: str) -> tuple[str | None, str | None]:
    """Maps a repository Python path like `src/pkg/sub.py` -> (`pkg.sub`, `pkg`)."""
    clean = norm_fp.replace("\\", "/").strip().lstrip("/")
    if not clean.endswith(".py"):
        return None, None
    skip_prefixes = ("tests/", "test/", "examples/", "example/", "docs/", "doc/", "benchmarks/", "scripts/")
    if clean.startswith(skip_prefixes) or any(f"/{seg}" in clean for seg in skip_prefixes):
        return None, None
    rel = clean[4:] if clean.startswith("src/") else clean
    parts = rel[:-3].split("/")
    if not parts or any(not p.isidentifier() for p in parts):
        return None, None
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        return None, None
    return ".".join(parts), parts[0]


def _resolve_relative_import(current_mod: str, current_file: str, imp_mod: str | None, level: int) -> str | None:
    if level == 0:
        return imp_mod
    pkg_parts = current_mod.split(".")
    is_pkg = current_file.endswith("/__init__.py") or current_file == "__init__.py"
    if not is_pkg and pkg_parts:
        pkg_parts = pkg_parts[:-1]
    up = max(0, level - 1)
    if up > len(pkg_parts):
        return None
    base = pkg_parts[: len(pkg_parts) - up] if up > 0 else pkg_parts
    if imp_mod:
        return ".".join([*base, *imp_mod.split(".")]) if base else imp_mod
    return ".".join(base) if base else None


def _extract_attr_name_list(node: ast.AST) -> list[str]:
    names: list[str] = []
    if isinstance(node, ast.Name):
        names.append(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            names.extend(_extract_attr_name_list(elt))
    return names


def _analyze_python_source(
    source: str,
    file_path: str,
    module_name: str | None,
    is_complete: bool,
    index: RepoSymbolIndex,
) -> None:
    norm_fp = file_path.replace("\\", "/").strip().lstrip("/")
    index.file_paths.add(norm_fp)

    mod_info = None
    if module_name:
        mod_info = index.modules.setdefault(
            module_name,
            ModuleSymbolInfo(module_name=module_name, file_path=norm_fp),
        )
        if not mod_info.file_path:
            mod_info.file_path = norm_fp

    try:
        tree = ast.parse(source)
        parsed_ok = True
    except SyntaxError:
        parsed_ok = False

    if not parsed_ok:
        # Fallback extraction for partial/truncated chunk slices
        current_cls: ClassSymbolInfo | None = None
        for line in source.splitlines():
            cls_m = re.match(r"^class\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(([^)]*)\))?:", line)
            if cls_m:
                cname = cls_m.group(1)
                bases = [b.strip().split(".")[-1] for b in (cls_m.group(2) or "").split(",") if b.strip()]
                index.all_symbols.add(cname)
                current_cls = index.classes.setdefault(cname, ClassSymbolInfo(name=cname, file_path=norm_fp))
                current_cls.bases.extend(b for b in bases if b not in current_cls.bases)
                if is_complete:
                    current_cls.is_complete = True
                if mod_info:
                    mod_info.defined_classes.add(cname)
                    mod_info.exports.add(cname)
                continue

            if line and not line[0].isspace() and not line.startswith("#"):
                current_cls = None

            if current_cls is not None:
                m_def = re.match(r"^\s+(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)", line)
                if m_def:
                    mname = m_def.group(1)
                    current_cls.members.add(mname)
                    index.all_symbols.add(mname)
                    if mname in ("__getattr__", "__getattribute__"):
                        current_cls.has_dynamic_getattr = True
                for attr_m in re.finditer(r"\bself\.([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|:)", line):
                    current_cls.members.add(attr_m.group(1))

            top_fn = re.match(r"^(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)", line)
            if top_fn:
                fname = top_fn.group(1)
                index.all_symbols.add(fname)
                if mod_info:
                    mod_info.defined_functions.add(fname)
                    mod_info.exports.add(fname)

        if mod_info and "def __getattr__" in source:
            mod_info.has_dynamic_getattr = True
            ga_idx = source.find("def __getattr__")
            ga_seg = source[ga_idx:]
            for eq_m in re.finditer(r"name\s*==\s*['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]", ga_seg):
                dep_sym = eq_m.group(1)
                hint = "deprecated alias"
                warn_m = re.search(r"warnings\.warn\((.*?),\s*(?:DeprecationWarning|PendingDeprecationWarning)", ga_seg[eq_m.start():], flags=re.DOTALL)
                if warn_m:
                    hint_text = re.sub(r"\s+", " ", warn_m.group(1)).replace('" "', '').replace("' '", "").strip()
                    hint = f"deprecated alias ({hint_text[:200]})"
                mod_info.deprecated_aliases[dep_sym] = hint
        return

    if mod_info:
        mod_info.is_parsed = True

    def _visit_top_stmt(stmt: ast.stmt) -> None:
        if isinstance(stmt, ast.ClassDef):
            cname = stmt.name
            index.all_symbols.add(cname)
            bases: list[str] = []
            for b in stmt.bases:
                if isinstance(b, ast.Name):
                    bases.append(b.id)
                elif isinstance(b, ast.Attribute):
                    bases.append(b.attr)
            cinfo = index.classes.setdefault(cname, ClassSymbolInfo(name=cname, file_path=norm_fp))
            cinfo.bases.extend(b for b in bases if b not in cinfo.bases)
            if is_complete:
                cinfo.is_complete = True
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    cinfo.members.add(item.name)
                    index.all_symbols.add(item.name)
                    if item.name in ("__getattr__", "__getattribute__"):
                        cinfo.has_dynamic_getattr = True
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Assign):
                            for tgt in sub.targets:
                                if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                                    cinfo.members.add(tgt.attr)
                        elif isinstance(sub, ast.AnnAssign):
                            tgt = sub.target
                            if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                                cinfo.members.add(tgt.attr)
                elif isinstance(item, ast.Assign):
                    for tgt in item.targets:
                        for n in _extract_attr_name_list(tgt):
                            cinfo.members.add(n)
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    cinfo.members.add(item.target.id)
            if mod_info:
                mod_info.defined_classes.add(cname)
                mod_info.exports.add(cname)

        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fname = stmt.name
            index.all_symbols.add(fname)
            if mod_info:
                mod_info.defined_functions.add(fname)
                mod_info.exports.add(fname)
                if fname == "__getattr__":
                    mod_info.has_dynamic_getattr = True
                    # Inspect `if name == "DeprecatedName": warnings.warn(...)` patterns
                    src_seg = ast.get_source_segment(source, stmt) or ""
                    for eq_m in re.finditer(r"name\s*==\s*['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]", src_seg):
                        dep_sym = eq_m.group(1)
                        hint = "deprecated alias"
                        warn_m = re.search(r"warnings\.warn\((.*?),\s*(?:DeprecationWarning|PendingDeprecationWarning)", src_seg[eq_m.start():], flags=re.DOTALL)
                        if warn_m:
                            hint_text = re.sub(r"\s+", " ", warn_m.group(1)).replace('" "', '').replace("' '", "").strip()
                            hint = f"deprecated alias ({hint_text[:200]})"
                        mod_info.deprecated_aliases[dep_sym] = hint

        elif isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                for n in _extract_attr_name_list(tgt):
                    index.all_symbols.add(n)
                    if mod_info:
                        mod_info.defined_vars.add(n)
                        mod_info.exports.add(n)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            n = stmt.target.id
            index.all_symbols.add(n)
            if mod_info:
                mod_info.defined_vars.add(n)
                mod_info.exports.add(n)
        elif isinstance(stmt, ast.ImportFrom) and mod_info and module_name:
            target_mod = _resolve_relative_import(module_name, norm_fp, stmt.module, stmt.level)
            for alias in stmt.names:
                exp_name = alias.asname or alias.name
                if exp_name == "*":
                    continue
                mod_info.exports.add(exp_name)
                if target_mod:
                    mod_info.reexports[exp_name] = (target_mod, alias.name)
        elif isinstance(stmt, ast.If):
            # Include conditional imports/defs (skip `if t.TYPE_CHECKING:` only for runtime exports)
            is_type_checking = (
                isinstance(stmt.test, ast.Attribute) and stmt.test.attr == "TYPE_CHECKING"
            ) or (isinstance(stmt.test, ast.Name) and stmt.test.id == "TYPE_CHECKING")
            if not is_type_checking:
                for sub_stmt in stmt.body + stmt.orelse:
                    _visit_top_stmt(sub_stmt)

    for top_stmt in tree.body:
        _visit_top_stmt(top_stmt)


def build_repository_symbol_index(
    db: Session | None = None,
    repository_id: int | None = None,
    evidence: list[dict[str, Any]] | None = None,
    baselines: dict[str, Any] | None = None,
) -> RepoSymbolIndex:
    """
    Constructs a repository-version-aware symbol index using complete reconstructed
    baselines first, then indexed DB code chunks, then current evidence chunks.
    """
    index = RepoSymbolIndex()
    per_file_text: dict[str, tuple[str, bool]] = {}

    if baselines:
        for fp, tb in baselines.items():
            content = getattr(tb, "content", None) if not isinstance(tb, dict) else tb.get("content")
            is_comp = bool(getattr(tb, "is_complete", False) if not isinstance(tb, dict) else tb.get("is_complete", False))
            norm_fp = (fp or "").replace("\\", "/").strip().lstrip("/")
            if norm_fp.endswith(".py") and content:
                per_file_text[norm_fp] = (content, is_comp)

    if db is not None and repository_id is not None:
        rows = (
            db.query(CodeChunk)
            .filter(
                CodeChunk.repository_id == repository_id,
                CodeChunk.source_type == "code",
                CodeChunk.file_path.notlike("examples/%"),
                CodeChunk.file_path.notlike("tests/%"),
                CodeChunk.file_path.notlike("docs/%"),
            )
            .order_by(CodeChunk.file_path.asc(), CodeChunk.start_line.asc())
            .limit(1500)
            .all()
        )
        grouped: dict[str, list[CodeChunk]] = {}
        for r in rows:
            norm_fp = (r.file_path or "").replace("\\", "/").strip().lstrip("/")
            if norm_fp.endswith(".py"):
                grouped.setdefault(norm_fp, []).append(r)

        for norm_fp, file_rows in grouped.items():
            if norm_fp in per_file_text and per_file_text[norm_fp][1]:
                continue
            acc_lines: list[str] = []
            prev_end = 0
            contiguous = bool(file_rows) and int(file_rows[0].start_line or 1) <= 1
            for ch in file_rows:
                s_ln = max(1, int(ch.start_line or 1))
                e_ln = max(s_ln, int(ch.end_line or s_ln))
                ch_lines = (ch.content or "").splitlines()
                if not acc_lines:
                    acc_lines.extend(ch_lines)
                    prev_end = e_ln
                    continue
                if s_ln > prev_end + 1:
                    contiguous = False
                matched_ov = 0
                max_ov = min(20, len(acc_lines), len(ch_lines))
                for ov in range(max_ov, 0, -1):
                    if [l.strip() for l in acc_lines[-ov:]] == [l.strip() for l in ch_lines[:ov]]:
                        matched_ov = ov
                        break
                if matched_ov == 0 and s_ln <= prev_end:
                    # Line-number fallback overlap if stripped whitespace drifted
                    est_ov = min(len(ch_lines), prev_end - s_ln + 1)
                    if est_ov > 0:
                        matched_ov = est_ov
                acc_lines.extend(ch_lines[matched_ov:])
                prev_end = max(prev_end, e_ln)
            if acc_lines:
                per_file_text[norm_fp] = ("\n".join(acc_lines), contiguous)

    if evidence:
        ev_grouped: dict[str, list[dict[str, Any]]] = {}
        for ch in evidence:
            norm_fp = (ch.get("file_path") or "").replace("\\", "/").strip().lstrip("/")
            if norm_fp.endswith(".py") and ch.get("content"):
                ev_grouped.setdefault(norm_fp, []).append(ch)
        for norm_fp, ev_rows in ev_grouped.items():
            if norm_fp in per_file_text:
                continue
            ev_rows_sorted = sorted(ev_rows, key=lambda c: int(c.get("start_line") or 0))
            merged_src = "\n".join((c.get("content") or "") for c in ev_rows_sorted)
            per_file_text[norm_fp] = (merged_src, len(ev_rows_sorted) == 1 and int(ev_rows_sorted[0].get("start_line") or 1) == 1)

    for norm_fp, (src, is_comp) in per_file_text.items():
        mod_name, top_pkg = _file_path_to_module(norm_fp)
        if top_pkg:
            index.top_level_packages.add(top_pkg)
        _analyze_python_source(src, norm_fp, mod_name, is_comp, index)

    # Resolve re-exported deprecated aliases onto package roots? (only when target module deprecates directly)
    return index


def _resolve_class_member(class_name: str, member: str, index: RepoSymbolIndex, seen: set[str] | None = None) -> tuple[bool, str | None]:
    """
    Returns `(exists_or_dynamic, reason_if_provably_missing)`.
    Only returns False when the class (and any indexed bases) is complete and lacks the member.
    """
    visited = seen or set()
    if class_name in visited:
        return True, None
    visited.add(class_name)

    cinfo = index.classes.get(class_name)
    if cinfo is None:
        return True, None
    if cinfo.has_dynamic_getattr or member in cinfo.members:
        return True, None

    if not cinfo.is_complete:
        return True, None

    all_bases_complete = True
    for base in cinfo.bases:
        if base in ("object", "Exception", "BaseException", "dict", "list"):
            continue
        if base not in index.classes:
            # External base class (e.g., Werkzeug Request/Client) may define inherited attrs
            all_bases_complete = False
            continue
        ok, _ = _resolve_class_member(base, member, index, visited)
        if ok:
            return True, None
        if not index.classes[base].is_complete:
            all_bases_complete = False

    if all_bases_complete:
        return False, f"Class `{class_name}` (defined in `{cinfo.file_path}`) does not define attribute `{member}`."
    return True, None


def verify_text_symbol_references(text: str | None, index: RepoSymbolIndex) -> list[str]:
    """
    Checks code-like symbol references in diagnostic/solution prose against `index`,
    returning factual uncertainty notes for deprecated aliases or provably missing attributes.
    """
    if not text or not index.modules:
        return []

    findings: list[str] = []
    seen_notes: set[str] = set()

    # Map deprecated aliases across parsed modules (e.g., RequestContext -> AppContext)
    dep_to_target: dict[str, tuple[str, str]] = {}
    for mod_name, minfo in index.modules.items():
        for dep_alias, hint in minfo.deprecated_aliases.items():
            dep_to_target[dep_alias] = (mod_name, hint)

    # 1. Check dotted `ClassName.attr` references (skip private standard dunders if not on class? check explicitly)
    for cls_name, attr in re.findall(r"\b([A-Z][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b", text):
        resolved_cls = cls_name
        if cls_name in dep_to_target and cls_name not in index.classes:
            # e.g., RequestContext alias points to AppContext in Flask 3.2
            mod_name, hint = dep_to_target[cls_name]
            note = f"Symbol `{cls_name}` in `{mod_name}` is a {hint}."
            if note not in seen_notes:
                seen_notes.add(note)
                findings.append(note)
            if "AppContext" in hint and "AppContext" in index.classes:
                resolved_cls = "AppContext"
        if resolved_cls in index.classes:
            ok, reason = _resolve_class_member(resolved_cls, attr, index)
            if not ok and reason:
                if cls_name != resolved_cls:
                    reason = f"Referenced `{cls_name}.{attr}`: {reason}"
                if reason not in seen_notes:
                    seen_notes.add(reason)
                    findings.append(reason)

    # 2. Check standalone deprecated alias usage
    for dep_alias, (mod_name, hint) in dep_to_target.items():
        if re.search(rf"\b{re.escape(dep_alias)}\b", text):
            note = f"Symbol `{dep_alias}` in `{mod_name}` is a {hint}."
            if note not in seen_notes:
                seen_notes.add(note)
                findings.append(note)

    return findings


def verify_generated_python_test(code: str | None, index: RepoSymbolIndex | None = None) -> tuple[bool, list[str]]:
    """
    Validates generated Python regression test code via AST syntax parsing,
    repository-package import verification, and static class-attribute verification.
    Allows dynamic Python patterns (`__getattr__`, external third-party/stdlib imports)
    to avoid false rejections.
    """
    if not code or not code.strip():
        return False, ["Generated verification test code is empty."]

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"SyntaxError in generated test at line {exc.lineno}: {exc.msg}"]

    if index is None or not index.top_level_packages:
        return True, []

    errors: list[str] = []
    imported_aliases: dict[str, tuple[str, str]] = {}  # local_name -> (mod_name, orig_name)

    dep_to_cls: dict[str, str] = {}
    for mod_name, minfo in index.modules.items():
        for dep_alias, hint in minfo.deprecated_aliases.items():
            if "Use 'AppContext'" in hint and "AppContext" in index.classes:
                dep_to_cls[dep_alias] = "AppContext"
            elif dep_alias in index.classes:
                dep_to_cls[dep_alias] = dep_alias

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            root_pkg = node.module.split(".")[0]
            if root_pkg not in index.top_level_packages:
                continue
            mod_info = index.modules.get(node.module)
            if mod_info is None or not mod_info.is_parsed:
                # Could be an unindexed submodule path inside package; check file prefix
                mod_rel_prefix = node.module.replace(".", "/")
                known_file = any(
                    fp.endswith(f"{mod_rel_prefix}.py") or fp.endswith(f"{mod_rel_prefix}/__init__.py")
                    for fp in index.file_paths
                )
                if not known_file:
                    errors.append(f"Module `{node.module}` was not found in indexed `{root_pkg}` package files.")
                continue

            for alias in node.names:
                if alias.name == "*":
                    continue
                local_name = alias.asname or alias.name
                imported_aliases[local_name] = (node.module, alias.name)
                if alias.name in mod_info.deprecated_aliases:
                    errors.append(
                        f"Imported deprecated symbol `{alias.name}` from `{node.module}` ({mod_info.deprecated_aliases[alias.name]})."
                    )
                    continue
                if alias.name in mod_info.exports:
                    continue
                # If module defines arbitrary dynamic __getattr__, only reject if it explicitly handles/excludes this name or has no wildcard
                if mod_info.has_dynamic_getattr:
                    continue
                # Also check if submodule exists directly (e.g. `from flask import ctx`)
                submod = f"{node.module}.{alias.name}"
                if submod in index.modules:
                    continue
                errors.append(
                    f"Cannot import `{alias.name}` from `{node.module}`: symbol is not defined or exported in `{mod_info.file_path}`."
                )

        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            cls_candidate = node.value.id
            target_cls = dep_to_cls.get(cls_candidate, cls_candidate)
            if target_cls in index.classes:
                ok, reason = _resolve_class_member(target_cls, node.attr, index)
                if not ok and reason:
                    if cls_candidate != target_cls:
                        reason = f"Invalid access `{cls_candidate}.{node.attr}`: {reason}"
                    errors.append(reason)

    dedup_errors = list(dict.fromkeys(errors))
    return len(dedup_errors) == 0, dedup_errors


def verify_test_against_issue_duplication(
    code: str | None,
    issue_text: str | None,
    evidence: list[dict[str, Any]] | None = None,
) -> tuple[bool, list[str]]:
    """
    Checks that a generated Python regression test includes concrete assertions and
    does not duplicate an already-passing test mentioned in the issue or retrieved
    test chunks when a distinct failing entrypoint was reported.
    """
    if not code or not code.strip():
        return False, ["Generated verification test code is empty."]

    try:
        tree = ast.parse(code)
    except SyntaxError:
        # Syntax errors are already reported by verify_generated_python_test.
        return True, []

    errors: list[str] = []

    defined_funcs = [
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
    ]

    called_names: set[str] = set()
    has_assertion = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            has_assertion = True
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                called_names.add(node.func.id)
                if node.func.id.startswith("assert"):
                    has_assertion = True
            elif isinstance(node.func, ast.Attribute):
                called_names.add(node.func.attr)
                if node.func.attr == "raises" or node.func.attr.startswith("assert"):
                    has_assertion = True

    if not has_assertion:
        errors.append(
            "Generated test contains no assertions or exception checks (`assert` or `pytest.raises`)."
        )

    issue_str = issue_text or ""
    issue_lower = issue_str.lower()

    # Collect existing test functions present in retrieved test files and those explicitly noted as passing.
    existing_test_bodies: dict[str, str] = {}
    for chunk in evidence or []:
        fp = (chunk.get("file_path") or "").replace("\\", "/").lower()
        content = chunk.get("content") or ""
        if not content or not (
            fp.startswith("tests/") or "/tests/" in fp or fp.startswith("test_") or "/test_" in fp
        ):
            continue
        for match in re.finditer(r"^\s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)\s*\(", content, re.MULTILINE):
            fn_name = match.group(1)
            existing_test_bodies.setdefault(fn_name, content[match.start() :])

    passing_test_names: set[str] = set()
    for match in re.finditer(
        r"(?:existing\s+(?:test\s+)?`?([A-Za-z_][A-Za-z0-9_]*)`?\s+(?:already\s+)?pass(?:es|ing)?|"
        r"`?(test_[A-Za-z0-9_]+)`?\s+(?:already\s+)?pass(?:es|ing)?)",
        issue_str,
        re.IGNORECASE,
    ):
        name = match.group(1) or match.group(2)
        if name and name.startswith("test_"):
            passing_test_names.add(name)

    for fn_name in defined_funcs:
        if fn_name in passing_test_names:
            errors.append(
                f"Generated test reuses the name of already-passing test `{fn_name}` from the issue/repository."
            )

    # If an existing passing test uses an indirect client call (e.g. test_client) while the issue
    # reports failure in direct context entry (e.g. test_request_context), ensure the generated test
    # does not replicate the passing path instead of the failing entrypoint.
    repro_block_match = re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", issue_str)
    repro_calls = {name for name in repro_block_match if name not in {"assert", "print", "pass", "open_session", "save_session"}}
    for passing_name in passing_test_names:
        body = (existing_test_bodies.get(passing_name) or "").lower()
        if "test_client" in body and "test_client" in called_names and "test_request_context" in issue_lower:
            if "test_request_context" not in called_names:
                errors.append(
                    f"Generated test calls `test_client()` like passing `{passing_name}` instead of reproducing `test_request_context()`."
                )
        elif "test_client" in repro_calls and False:  # no-op guard for clarity
            pass

    dedup_errors = list(dict.fromkeys(errors))
    return len(dedup_errors) == 0, dedup_errors


_ISSUE_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "when", "what", "does", "not",
    "error", "issue", "bug", "feature", "design", "request", "test", "tests", "spec",
    "file", "files", "code", "source", "target", "targets", "support", "admit", "add",
    "new", "use", "only", "path", "paths", "line", "lines", "should", "must", "need",
    "check", "checks", "value", "values", "true", "false", "null", "none", "return",
    "import", "const", "async", "await", "describe", "expect", "assert",
    "pass", "fail", "raw", "binary", "host", "hosts", "existing", "proposed", "option",
    "options", "rule", "rules", "change", "changes", "case", "cases", "work", "works",
})


def extract_issue_domain_tokens(
    issue_text: str | None,
    understanding: dict[str, Any] | None = None,
) -> set[str]:
    """
    Extracts salient domain, component, and path-stem tokens from an issue description
    and structured IssueUnderstanding payload across any programming language.
    """
    tokens: set[str] = set()
    und = understanding or {}
    candidates: list[str] = [issue_text or ""]
    for key in ("technical_terms", "suspected_components"):
        val = und.get(key)
        if isinstance(val, list):
            candidates.extend(str(v) for v in val if v)

    for raw in candidates:
        for path_part in re.findall(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+", raw):
            stem = path_part.rsplit("/", 1)[-1].split(".")[0].lower()
            if len(stem) >= 3 and stem not in _ISSUE_STOPWORDS:
                tokens.add(stem)
        for ident in re.findall(r"[A-Za-z0-9_]{3,}", raw):
            low = ident.lower()
            if low not in _ISSUE_STOPWORDS and not low.isdigit():
                tokens.add(low)
    return tokens


_MISSING_CONTEXT_PATTERNS = (
    re.compile(
        r"\b(?:no|without|lacks?)\s+(?:relevant\s+)?(?:source\s+)?(?:code|implementation|repository)\s+(?:context|evidence|files?|snippets?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:not\s+present|absent|missing|unavailable|omitted|not\s+included|not\s+found|not\s+contained)\s+(?:in|from|within)\s+(?:the\s+)?(?:retrieved|provided|available|given|relevant)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:retrieved|provided|available|given)\s+(?:source\s+)?(?:context|code|files?|snippets?|evidence)\b[^.\n]{0,120}\b(?:do(?:es)?\s+not|doesn't|don't|cannot)\s+(?:contain|include|cover)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bexclusively\s+related\s+to\b",
        re.IGNORECASE,
    ),
)


def _normalize_rel_path(path: str | None) -> str:
    clean = str(path or "").strip().replace("\\", "/")
    while clean.startswith("./"):
        clean = clean[2:]
    return clean.lstrip("/")


def _chunk_matches_issue_tokens(chunk: dict[str, Any], tokens: set[str]) -> bool:
    fp = _normalize_rel_path(chunk.get("file_path")).lower()
    stem = fp.rsplit("/", 1)[-1].split(".")[0] if fp else ""
    if stem and len(stem) >= 4 and stem in tokens:
        return True
    content_low = (chunk.get("content") or "").lower()
    if content_low and sum(1 for tok in tokens if len(tok) >= 4 and tok in content_low) >= 2:
        return True
    return False


def diagnosis_reports_missing_context(
    root_cause: dict[str, Any] | None,
    evidence_analysis: dict[str, Any] | None = None,
) -> bool:
    """
    Returns True when diagnosis text or missing-evidence notes indicate that the
    relevant source code was absent from retrieved repository snippets.
    """
    rc = root_cause or {}
    ea = evidence_analysis or {}
    texts: list[str] = [str(rc.get("failure_mechanism") or "")]
    for field in (rc.get("uncertainties"), ea.get("missing_evidence_details")):
        if isinstance(field, list):
            texts.extend(str(item) for item in field if item)
    combined = "\n".join(texts)
    return any(pat.search(combined) for pat in _MISSING_CONTEXT_PATTERNS)


def _path_reported_missing_in_diagnosis(
    path: str,
    root_cause: dict[str, Any] | None,
    evidence_analysis: dict[str, Any] | None = None,
) -> bool:
    norm = _normalize_rel_path(path).lower()
    if not norm:
        return False
    basename = norm.rsplit("/", 1)[-1]
    stem = basename.split(".")[0]
    rc = root_cause or {}
    ea = evidence_analysis or {}
    clause_sep = re.compile(r"\.\s+|[;,\n]+|\b(?:whereas|while|however|but|unlike)\b", re.IGNORECASE)
    clauses: list[str] = clause_sep.split(str(rc.get("failure_mechanism") or ""))
    for field in (rc.get("uncertainties"), ea.get("missing_evidence_details")):
        if isinstance(field, list):
            for item in field:
                clauses.extend(clause_sep.split(str(item or "")))
    for clause in clauses:
        cl = clause.lower()
        mentions_path = norm in cl or (len(basename) >= 5 and basename in cl) or (len(stem) >= 5 and stem in cl)
        if mentions_path and any(pat.search(clause) for pat in _MISSING_CONTEXT_PATTERNS):
            return True
    return False


def evidence_covers_issue_targets(
    issue_text: str | None,
    understanding: dict[str, Any] | None,
    evidence: list[dict[str, Any]] | None,
) -> bool:
    """
    Returns True when at least one retrieved evidence chunk matches salient path stems
    or non-generic domain terms from the issue.
    """
    if not evidence:
        return False
    tokens = extract_issue_domain_tokens(issue_text, understanding)
    if not tokens:
        return True
    return any(_chunk_matches_issue_tokens(chunk, tokens) for chunk in evidence)


def filter_relevant_affected_paths(
    candidate_paths: list[str],
    issue_text: str | None,
    understanding: dict[str, Any] | None,
    root_cause: dict[str, Any] | None,
    evidence: list[dict[str, Any]] | None,
    evidence_analysis: dict[str, Any] | None = None,
    has_confirmed_citations: bool = False,
    patch_accepted: bool = False,
) -> list[str]:
    """
    Filters candidate affected_components paths so unrelated files present only in
    noisy RAG chunks (or explicitly reported missing from retrieved snippets) are
    never emitted, while preserving genuinely relevant evidence-backed files.
    """
    deduped = list(dict.fromkeys(_normalize_rel_path(p) for p in candidate_paths if p and _normalize_rel_path(p)))
    if not deduped or patch_accepted:
        return deduped

    rc = root_cause or {}
    rc_cat = str(rc.get("category") or (understanding or {}).get("category") or "").lower()
    missing_ctx = diagnosis_reports_missing_context(rc, evidence_analysis)
    tokens = extract_issue_domain_tokens(issue_text, understanding)
    salient_long = {t for t in tokens if len(t) >= 4}
    ev_list = list(evidence or [])
    ev_covers = evidence_covers_issue_targets(issue_text, understanding, ev_list)
    has_chunk_content = any(bool((c.get("content") or "").strip()) for c in ev_list)

    if not ev_covers and (
        missing_ctx
        or (
            rc_cat in ("feature_request", "enhancement", "question", "documentation")
            and len(salient_long) >= 2
            and has_chunk_content
        )
    ):
        return []

    kept: list[str] = []
    for path in deduped:
        if _path_reported_missing_in_diagnosis(path, rc, evidence_analysis):
            continue
        matching_chunks = [c for c in ev_list if _normalize_rel_path(c.get("file_path")) == path]
        if (
            matching_chunks
            and len(salient_long) >= 2
            and any((c.get("content") or "").strip() for c in matching_chunks)
            and (
                ev_covers
                or not has_confirmed_citations
                or rc_cat in ("feature_request", "enhancement", "question", "documentation")
            )
            and not any(_chunk_matches_issue_tokens(c, tokens) for c in matching_chunks)
        ):
            # Exclude noisy unrelated evidence files unless category is a bug whose only non-empty evidence lacks tokens and no missing context was flagged.
            if ev_covers or rc_cat in ("feature_request", "enhancement", "question", "documentation") or missing_ctx:
                continue
        kept.append(path)
    return kept


def verify_test_relevance_to_issue(
    code: str | None,
    issue_text: str | None,
    understanding: dict[str, Any] | None = None,
    root_cause: dict[str, Any] | None = None,
    evidence: list[dict[str, Any]] | None = None,
) -> tuple[bool, list[str]]:
    """
    Language-agnostic guard that rejects generated verification tests built solely
    around unrelated subsystems present in noisy retrieval chunks (e.g. ADB tests
    emitted for a Ghidra raw-binary feature request) while sharing zero domain tokens
    with the issue itself.
    """
    if not code or not code.strip():
        return True, []

    code_low = code.lower()
    issue_tokens = extract_issue_domain_tokens(issue_text, understanding)
    salient_long_tokens = {t for t in issue_tokens if len(t) >= 4}
    if len(salient_long_tokens) < 2:
        return True, []

    code_issue_hits = sum(1 for tok in salient_long_tokens if tok in code_low)
    if code_issue_hits > 0:
        return True, []

    unrelated_markers: list[str] = []
    for chunk in evidence or []:
        fp = _normalize_rel_path(chunk.get("file_path"))
        stem = fp.rsplit("/", 1)[-1].split(".")[0].lower() if fp else ""
        if stem and len(stem) >= 4 and stem not in issue_tokens and stem in code_low:
            unrelated_markers.append(stem)

    rc = root_cause or {}
    missing_ctx = rc.get("is_confirmed") is False or diagnosis_reports_missing_context(rc)
    ev_covers = evidence_covers_issue_targets(issue_text, understanding, evidence)

    if unrelated_markers or (missing_ctx and not ev_covers) or (
        rc.get("category") in ("feature_request", "enhancement") and not ev_covers
    ):
        sample = ", ".join(dict.fromkeys(unrelated_markers[:3])) if unrelated_markers else "retrieved context"
        return False, [
            f"Generated test references unrelated code (`{sample}`) and matches none of the issue's target components or terms."
        ]

    return True, []

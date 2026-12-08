"""Architecture purity AST guard for SwaraScope core/.

Ensures the headless DSP/ML core remains strictly UI- and web-framework-agnostic
with zero imports of ``streamlit``, ``fastapi``, ``flask``, or ``app``.
"""

from __future__ import annotations

import ast
from pathlib import Path

FORBIDDEN_TOP_LEVEL_MODULES = frozenset({"streamlit", "fastapi", "flask", "app"})
REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = REPO_ROOT / "core"


def _iter_imported_roots(tree: ast.AST) -> list[tuple[int, str]]:
    """Yield ``(lineno, top_level_module)`` for every import node in an AST."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                found.append((node.lineno, root))
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                found.append((node.lineno, root))
    return found


def test_core_packages_exist() -> None:
    expected = {"ingest", "separation", "pitch", "gamaka", "cache"}
    present = {p.name for p in CORE_DIR.iterdir() if p.is_dir() and (p / "__init__.py").is_file()}
    missing = expected - present
    assert not missing, f"Missing expected core packages: {sorted(missing)}"


def test_zero_ui_or_app_imports_in_core() -> None:
    py_files = sorted(CORE_DIR.rglob("*.py"))
    assert py_files, f"No Python files found under {CORE_DIR}"

    violations: list[str] = []
    for py_file in py_files:
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
        for lineno, root in _iter_imported_roots(tree):
            if root in FORBIDDEN_TOP_LEVEL_MODULES:
                rel = py_file.relative_to(REPO_ROOT)
                violations.append(f"{rel}:{lineno} imports forbidden module '{root}'")

    assert not violations, "Architecture purity violations detected:\n" + "\n".join(violations)

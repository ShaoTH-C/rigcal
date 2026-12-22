"""Names and files the docstrings point at, and the README's python, still work."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "rigcal"
MODULES = sorted(SRC.rglob("*.py"))
PY_FILES = MODULES + sorted((ROOT / "bench").glob("*.py"))
PROSE_FILES = PY_FILES + [ROOT / "README.md", ROOT / "ARCHITECTURE.md"]

CROSS_REF = re.compile(r":(?:func|class|meth|mod|attr|data|exc):`~?([A-Za-z_][\w.]*)`")
PATH_REF = re.compile(r"\b((?:tests|bench)/[a-z_]+\.py)\b")


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _has(obj: object, attr: str) -> bool:
    return hasattr(obj, attr) or attr in getattr(obj, "__annotations__", {})


def _resolves(ref: str) -> bool:
    parts = ref.split(".")
    for split in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:split]))
        except Exception:
            continue
        for attr in parts[split:]:
            if not _has(obj, attr):
                break
            obj = getattr(obj, attr, object())
        else:
            return True
    return False


def test_qualified_cross_references_resolve():
    broken = {}
    for path in PY_FILES:
        for m in CROSS_REF.finditer(_text(path)):
            ref = m.group(1)
            if ref.startswith("rigcal") and not _resolves(ref):
                broken.setdefault(ref, set()).add(path.relative_to(ROOT).as_posix())
    assert not broken, "\n".join(f"{r} <- {', '.join(sorted(f))}" for r, f in broken.items())


def test_referenced_files_exist():
    missing = {}
    for path in PROSE_FILES:
        for m in PATH_REF.finditer(_text(path)):
            if not (ROOT / m.group(1)).exists():
                missing.setdefault(m.group(1), set()).add(path.relative_to(ROOT).as_posix())
    assert not missing, "\n".join(f"{r} <- {', '.join(sorted(f))}" for r, f in missing.items())


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_all_entries_exist(path: Path):
    rel = path.relative_to(ROOT / "src")
    name = "rigcal" + "".join(f".{p}" for p in rel.with_suffix("").parts[1:])
    module = importlib.import_module(name)
    declared = getattr(module, "__all__", None)
    if declared is None:
        return
    missing = [n for n in declared if not hasattr(module, n)]
    assert not missing, f"{name}.__all__ names {missing}, which do not exist"


def test_every_public_module_has_a_docstring():
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(ROOT / "src").with_suffix("")
        module = importlib.import_module("rigcal" + "".join(f".{p}" for p in rel.parts[1:]))
        assert module.__doc__ and len(module.__doc__.strip()) > 40, f"{module.__name__}"


def test_readme_python_runs(capsys):
    blocks = re.findall(r"```python\n(.*?)```", _text(ROOT / "README.md"), re.S)
    assert blocks
    for block in blocks:
        exec(compile(block, "README.md", "exec"), {})
    assert "1-sigma" in capsys.readouterr().out

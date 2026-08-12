"""Invariants on the prose, because in this library the prose is load bearing.

Docstrings here carry conventions, frames and units that the code cannot state on its own, and a
docstring that points at a renamed function is worse than one that says nothing: it is confidently
wrong in the exact place someone went looking for an answer. These checks are cheap and they have
already caught a reference to a renamed test module, a reference to a renamed view generator, an
``__all__`` entry naming a function that did not exist, and a claim that the noise model used a
left perturbation after it had been changed to a right one.
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "rigcal"
PY_FILES = sorted(SRC.rglob("*.py")) + sorted((ROOT / "bench").rglob("*.py"))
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


@pytest.mark.parametrize("path", PY_FILES, ids=lambda p: p.name)
def test_all_entries_exist(path: Path):
    rel = path.relative_to(ROOT / "src") if str(path).startswith(str(SRC)) else None
    if rel is None:
        pytest.skip("bench scripts are not importable modules")
    name = "rigcal" + "".join(f".{p}" for p in rel.with_suffix("").parts[1:])
    module = importlib.import_module(name)
    declared = getattr(module, "__all__", None)
    if declared is None:
        return
    missing = [n for n in declared if not hasattr(module, n)]
    assert not missing, f"{name}.__all__ names {missing}, which do not exist"


EM_DASH, EN_DASH = "\u2014", "\u2013"
SYMBOL_START = "\u2100"
ALLOWED_SYMBOLS = "\u2500\u2502"


@pytest.mark.parametrize("path", PROSE_FILES, ids=lambda p: p.name)
def test_no_em_dashes_or_emoji(path: Path):
    text = _text(path)
    assert EM_DASH not in text and EN_DASH not in text, f"{path.name} has an em or en dash"
    for ch in text:
        assert ch < SYMBOL_START or ch in ALLOWED_SYMBOLS, (
            f"{path.name} has {ch!r} (U+{ord(ch):04X})"
        )


def test_every_public_module_has_a_docstring():
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(ROOT / "src").with_suffix("")
        module = importlib.import_module("rigcal" + "".join(f".{p}" for p in rel.parts[1:]))
        assert module.__doc__ and len(module.__doc__.strip()) > 40, f"{module.__name__}"

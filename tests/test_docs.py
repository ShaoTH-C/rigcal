from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "rigcal"
MODULES = sorted(SRC.rglob("*.py"))
TEXTS = MODULES + [p for pat in ("bench/*.py", "*.md", "docs/*.md") for p in sorted(ROOT.glob(pat))]

PATH_REF = re.compile(r"\b((?:tests|bench)/[a-z_]+\.py)\b")


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_referenced_files_exist():
    missing = {}
    for path in TEXTS:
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


def test_readme_python_runs(capsys):
    blocks = re.findall(r"```python\n(.*?)```", _text(ROOT / "README.md"), re.S)
    assert blocks
    for block in blocks:
        exec(compile(block, "README.md", "exec"), {})
    assert "1-sigma" in capsys.readouterr().out

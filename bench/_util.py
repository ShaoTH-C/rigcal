from __future__ import annotations

from collections.abc import Sequence


def table(headers: Sequence[str], rows: Sequence[Sequence[object]], gap: int = 2) -> str:
    cells = [[str(h) for h in headers]] + [[str(c) for c in r] for r in rows]
    width = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    pad = " " * gap
    out = [pad.join(h.ljust(w) for h, w in zip(cells[0], width, strict=True)).rstrip()]
    out.append(pad.join("-" * w for w in width))
    for row in cells[1:]:
        out.append(
            pad.join(
                c.ljust(w) if i == 0 else c.rjust(w)
                for i, (c, w) in enumerate(zip(row, width, strict=True))
            ).rstrip()
        )
    return "\n".join(out)


def heading(text: str) -> str:
    return f"\n{text}\n{'=' * len(text)}"

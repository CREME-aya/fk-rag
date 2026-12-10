"""Split a body into 500-800 character chunks, preferring heading boundaries."""
import math
import re

HEADING = re.compile(r"^#{1,6} ", re.M)


def _split_long(text: str, high: int) -> list[str]:
    count = math.ceil(len(text) / high)
    size = math.ceil(len(text) / count)
    return [text[i:i + size] for i in range(0, len(text), size)]


def chunk(body: str, *, low: int = 500, high: int = 800) -> list[str]:
    body = body.strip()
    if not body:
        return []
    starts = [m.start() for m in HEADING.finditer(body)]
    if not starts or starts[0] != 0:
        starts.insert(0, 0)
    sections = [body[a:b].strip() for a, b in zip(starts, starts[1:] + [len(body)])]
    pieces = []
    for section in filter(None, sections):
        pieces.extend(_split_long(section, high) if len(section) > high else [section])
    merged = []
    for piece in pieces:
        if merged and len(piece) < low and len(merged[-1]) + len(piece) + 2 <= high:
            merged[-1] = merged[-1] + "\n\n" + piece
        else:
            merged.append(piece)
    return merged

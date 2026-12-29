"""Lossless integer line command selection for standalone semantic SVGs."""

from __future__ import annotations

import re
from array import array

from .research_git import ResearchGitError
from .research_semantic_svg import _PATH, read_semantic_svg

# The full document is bounded by read_semantic_svg. Keep endpoints and
# differences exactly representable even for single-precision renderers.
_NUMBER = re.compile(r" *(-?[0-9]{1,7})(?![0-9]) *")
_COMMANDS = "MlhvHV"


class _Unsupported(Exception):
    """Leave an entire path unchanged if any of its subpaths is unsupported."""


def _points(ring):
    """Decode a single absolute moveto and its lines, excluding the final Z."""
    if not ring.startswith("M"):
        raise _Unsupported
    pos = 1

    def number():
        nonlocal pos
        token = _NUMBER.match(ring, pos)
        if not token:
            raise _Unsupported
        pos = token.end()
        return int(token[1])

    # M remains active for its implicit absolute line pairs. Once an explicit
    # command has been read, all following pairs use that command instead.
    command = "M"
    points = array("i")
    while pos < len(ring):
        if points and ring[pos] in "lhvHV":
            command = ring[pos]
            pos += 1
        if command == "M":
            x, y = number(), number()
        elif command == "l":
            x, y = x + number(), y + number()
        elif command in "hH":
            x = number() + (x if command == "h" else 0)
        else:
            y = number() + (y if command == "v" else 0)
        if abs(x) > 1_000_000 or abs(y) > 1_000_000:
            raise _Unsupported
        points.extend((x, y))
    if not points:
        raise _Unsupported
    return points


def _pair(x, y):
    return f"{x} {y}" if y >= 0 else f"{x}{y}"


def _forms(points, i):
    x, y = points[i], points[i + 1]
    dx, dy = x - points[i - 2], y - points[i - 1]
    forms = {"M": _pair(x, y), "l": _pair(dx, dy)}
    if not dy:
        forms.update(h=str(dx), H=str(x))
    if not dx:
        forms.update(v=str(dy), V=str(y))
    return forms


def _emit(previous, command, arguments):
    if previous != command:
        return command + arguments
    # A minus sign also separates numeric tokens. For M this continuation
    # encodes a line, whereas an explicit second M would move the pen.
    return arguments if arguments.startswith("-") else " " + arguments


def _shortest(ring):
    points = _points(ring)
    # Viterbi over the last command. Keep only lengths and six single-byte
    # backpointers per edge, never a growing string for each possible prefix.
    costs = {"M": 0}
    parents = {c: bytearray() for c in _COMMANDS}
    for i in range(2, len(points), 2):
        best = min(costs, key=costs.get)
        forms = _forms(points, i)
        following = {}
        for cmd in _COMMANDS:
            # Repeating a command saves at most one byte. A costlier prefix
            # can therefore only tie the minimum. M must continue the initial M.
            prev = cmd if cmd == "M" or costs.get(cmd) == costs[best] else best
            parents[cmd].append(ord(prev))
            if cmd in forms:
                following[cmd] = costs[prev] + len(_emit(prev, cmd, forms[cmd]))
        costs = following

    cmd = min(costs, key=costs.get)
    start = "M" + _pair(points[0], points[1])
    if len(start) + costs[cmd] >= len(ring):
        return ring
    steps = []
    for i in range(len(points) - 2, 0, -2):
        prev = chr(parents[cmd][i // 2 - 1])
        steps.append(_emit(prev, cmd, _forms(points, i)[cmd]))
        cmd = prev
    return start + "".join(reversed(steps))


def _compact_path(match):
    path = match[2]
    try:
        rings = [_shortest(r.strip()) for r in path[:-1].split("Z")]
    except _Unsupported:
        return match[0]
    return f'<path fill="#{match[1]}" d="{"Z".join(rings)}Z"/>'


def compact_semantic_svg(svg: str) -> str:
    """Shorten integer line commands without changing vertices or paint order.

    Accept only the canonical host dialect recognized by read_semantic_svg.
    Recode closed M subpaths containing implicit absolute lines and H, V, h,
    v or l commands. Keep unsupported path data verbatim. This is a textual
    optimization, not a general SVG validator, repairer or simplifier.
    The number of states is fixed, so time and space are linear in input size.
    """
    original = read_semantic_svg(svg)
    # Only filled paths match. Clip paths, groups, title and views stay intact.
    result = _PATH.sub(_compact_path, svg)
    checked = read_semantic_svg(result)
    if len(result) > len(svg) or checked != dict(original, bytes=len(result)):
        raise ResearchGitError("compaction violated the semantic SVG contract")
    return result

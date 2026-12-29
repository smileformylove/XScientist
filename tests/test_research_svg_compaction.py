"""Equivalent path encodings under the semantic SVG reader's dialect."""

from itertools import product
import re

import pytest

from xscientist.research_git import ResearchGitError
from xscientist.research_semantic_svg import encode_semantic_svg, read_semantic_svg
from xscientist.research_svg_compaction import compact_semantic_svg

_HEADER = '<svg xmlns="http://www.w3.org/2000/svg" width="600" height="400" fill-rule="evenodd">'
_PATH = '<path fill="#abc" d="{}"/>'


def _svg(path):
    return _HEADER + _PATH.format(path) + "</svg>"


def _short(path):
    svg = compact_semantic_svg(_svg(path))
    assert compact_semantic_svg(svg) == svg
    assert len(svg) <= len(_svg(path))
    return re.search(r' d="([^"]+)"', svg)[1]


def test_mixed_absolute_relative_and_implicit_commands():
    assert _short("M100 100 105 100 105 99 0 99 0 2Z") == "M100 100h5v-1H0V2Z"
    assert _short("M10 11 0 0 -1 -2 -2 -3Z") == "M10 11 0 0-1-2-2-3Z"
    assert _short("M500 500h-498v-497h5 3 2-1-2-3Z") == "M500 500H2V3h5 3 2-1-2-3Z"
    assert _short("M 0 0 V 100 V 99 H 21 20 l -1 -1 -2 -2Z") == (
        "M0 0v100-1h21-1l-1-1-2-2Z"
    )


def test_preserve_paint_order_clip_views_and_closed_subpaths():
    clip = '<defs><clipPath id="roi"><path d="M1 2H6V7H1Z"/></clipPath></defs>'
    group = '<g clip-path="url(#roi)">'
    path = _PATH.format("M100 100 105 100 105 99 0 99 0 2ZM 0 0 1 1 Z")
    overlay = path.replace("#abc", "#def")
    drawing = _HEADER + clip + path + group + overlay + "</g></svg>"
    old = encode_semantic_svg(
        drawing,
        [dict(label="traffic light", box=[1, 2, 6, 7], confidence=0.9)],
        byte_cap=1024,
    )
    short = compact_semantic_svg(old)
    assert short == old.replace(
        "M100 100 105 100 105 99 0 99 0 2ZM 0 0 1 1 Z",
        "M100 100h5v-1H0V2ZM0 0 1 1Z",
    )
    assert read_semantic_svg(short) == dict(read_semantic_svg(old), bytes=len(short))


def _all_lengths(vertices, previous="M"):
    # Independent exhaustive search on tiny examples, including repeated
    # commands, implicit absolute lines and moves of length zero.
    if len(vertices) == 1:
        yield 1  # Final close command
        return
    (x, y), (a, b) = vertices[:2]
    choices = {"l": [a - x, b - y]}
    if previous == "M":
        choices["M"] = [a, b]
    if a == x:
        choices.update(v=[b - y], V=[b])
    if b == y:
        choices.update(h=[a - x], H=[a])
    for op, args in choices.items():
        cost = sum(len(str(n)) for n in args)
        cost += int(op != previous or args[0] >= 0)
        if len(args) == 2:
            cost += int(args[1] >= 0)
        for rest in _all_lengths(vertices[1:], op):
            yield cost + rest


def _vertices(path):
    # Interpret integer commands independently of the optimizer.
    tokens = iter(re.findall(r"[A-Za-z]|-?\d+", path))
    assert next(tokens) == "M"
    x, y = int(next(tokens)), int(next(tokens))
    yield x, y
    command = "M"
    for token in tokens:
        if token == "Z":
            return
        if token.isalpha():
            command, token = token, next(tokens)
        n = int(token)
        if command in ("M", "l"):
            x, y = (0, 0) if command == "M" else (x, y)
            x, y = x + n, y + int(next(tokens))
        elif command.lower() == "v":
            y = n if command == "V" else y + n
        else:
            assert command in ("h", "H")
            x = n if command == "H" else x + n
        yield x, y
    raise AssertionError("missing close command")


def test_minimum_size_and_identical_vertices_including_degenerate_lines():
    coordinates = [(-1, -1), (0, 0), (15, 0), (15, 12), (15, -1)]
    for points in product(coordinates, repeat=4):
        plain = "M" + " ".join(f"{x} {y}" for x, y in points) + "Z"
        path = _short(plain)
        assert tuple(_vertices(path)) == points
        x, y = points[0]
        first = len(f"M{x} {y}") - int(y < 0)
        assert len(path) == first + min(_all_lengths(points))


@pytest.mark.parametrize(
    "suffix",
    [
        "M0 0 1Z",
        "M1 2l-1Z",
        "M0 0vZ",
        "M0 0HH1Z",
        "M1--2Z",
        "MZ",
        "M1 2M3 4Z",
        "M1000000 0h1Z",
        "M" + "7" * 5000 + " 0Z",
    ],
)
def test_unsupported_subpath_leaves_entire_path_untouched(suffix):
    path = "M500 500h-498v-497Z" + suffix
    assert _short(path) == path


@pytest.mark.parametrize(
    "svg",
    [
        _svg("M0 0C1 2 3 4 5 6Z"),
        _svg("M0 0Z").replace("#abc", "#aabbcc"),
        _HEADER + '<image href="photo.png"/></svg>',
        _HEADER + "<script/></svg>",
        _svg("M0 0" + " 0" * 524288 + "Z"),
    ],
)
def test_reject_noncanonical_or_out_of_contract_data(svg):
    with pytest.raises(ResearchGitError):
        compact_semantic_svg(svg)


def test_long_path_does_not_require_recursion_or_prefix_strings():
    body = "M0 0" + " 1 0 0 0" * 5000 + "Z"
    result = _short(body)
    assert list(_vertices(result)) == list(_vertices(body))

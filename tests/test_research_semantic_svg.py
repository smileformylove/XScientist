import pytest
from xscientist.research_git import ResearchGitError
from xscientist.research_semantic_svg import encode_semantic_svg, read_semantic_svg

HEAD = '<svg xmlns="http://www.w3.org/2000/svg" width="30" height="20" fill-rule="evenodd">'
P = '<path id="b1" fill="#aaffaa" d="M0 0H10V10H0Z"/>'
DRAW = HEAD + P + "</svg>"
A = dict(label="fire hydrant", box=[3, 2, 16, 18], confidence=0.9)
B = dict(label="cup", box=[12, 3, 19, 8], confidence=0.9)


def code(objects, limit=1024, svg=DRAW):
    return encode_semantic_svg(svg, objects, byte_cap=limit)


def test_named_views_preserve_position_order_and_shorten_paths():
    s = code([B, A, B])
    assert s == code([A, B])
    assert "<title>fire hydrant, cup</title>" in s
    assert '<view id="fire_hydrant-1" viewBox="3 2 13 16"/>' in s
    assert '#afa"' in s and '"b1"' not in s
    assert read_semantic_svg(s) == dict(
        width=30,
        height=20,
        bytes=len(s.encode()),
        objects=[
            dict(label=A["label"], box=A["box"], view_id="fire_hydrant-1"),
            dict(label=B["label"], box=B["box"], view_id="cup-2"),
        ],
    )


def test_fit_is_whole_and_counts_metadata():
    short = code([])
    assert len(short) < len(DRAW) and read_semantic_svg(short)["objects"] == []
    assert code([A], len(short)) == short
    assert code([A, B], len(code([A]))) == code([A])
    with pytest.raises(ResearchGitError):
        code([], len(short) - 1)


def test_repair_layer_and_repeated_label():
    clip = '<defs><clipPath id="roi"><path d="M3 2H8V9H3Z"/></clipPath></defs>'
    svg = HEAD + clip + P + '<g clip-path="url(#roi)">' + P + "</g></svg>"
    result = code([A, dict(A, box=B["box"])], svg=svg)
    assert clip in result and "url(#roi)" in result
    assert read_semantic_svg(result)["objects"][1]["view_id"] == "fire_hydrant-2"


@pytest.mark.parametrize(
    "obj",
    [
        dict(A, label='cat"><script>'),
        dict(A, confidence=True),
        dict(A, box=[0, 0, 31, 2]),
        dict(A, box=[0, 0, 0, 2]),
        dict(A, label="a" * 49),
        dict(A, box=[0, 0, 1.0, 2]),
    ],
)
def test_invalid_object(obj):
    with pytest.raises(ResearchGitError):
        code([obj])


@pytest.mark.parametrize(
    "fragment", ["<script/>", '<image href="x"/>', "<title>dog</title>", "<g></g>"]
)
def test_unexpected_svg(fragment):
    with pytest.raises(ResearchGitError):
        code([], svg=DRAW.replace(P, P + fragment))


@pytest.mark.parametrize(
    "a,b",
    [("cup-2", "cup-1"), ("3 2 13", "29 2 13"), (", cup", ""), ("cup-2", "cat-2")],
)
def test_reject_changed_summary(a, b):
    with pytest.raises(ResearchGitError):
        read_semantic_svg(code([A, B]).replace(a, b))


def test_read_regions_and_shorter_code_through_cli(tmp_path, capsys):
    import hashlib
    import json
    from xscientist.research_cli import main

    path = tmp_path / "code.svg"
    src = code([A], svg=DRAW.replace("M0 0H10V10H0Z", "M5 5 6 5 6 8 5 8Z"))
    path.write_bytes(src.encode("ascii"))
    args = ["methods", "svg-inspect", "--file", str(path), "--json"]
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary == dict(
        read_semantic_svg(src), sha256=hashlib.sha256(path.read_bytes()).hexdigest()
    )
    assert main(args + ["--compact"]) == 0
    result = json.loads(capsys.readouterr().out)
    short = result.pop("compact")
    assert summary == result
    assert 0 < short["saved"] == len(src) - len(short["svg"])
    assert short["bytes"] == len(short["svg"])
    assert short["sha256"] == hashlib.sha256(short["svg"].encode("ascii")).hexdigest()
    assert read_semantic_svg(short["svg"])["objects"] == summary["objects"]
    assert path.read_text() == src
    path.write_bytes(b"\xff")
    assert main(args) == 2
    assert "invalid semantic SVG" in capsys.readouterr().err

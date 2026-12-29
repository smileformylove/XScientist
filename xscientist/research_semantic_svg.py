"""Compact host-generated path drawings with addressable semantic regions.

An SVG view is a named viewport, not a segmentation mask. Objects must be
measured on the rendered drawing by the caller. The document records the
label and location, not a detector receipt or proof of visual fidelity.
Only the narrow host path dialect below is accepted, not general XML.
"""

from __future__ import annotations

import re

from .research_git import ResearchGitError
from .research_transfer_evaluation import _fields
from .research_visual_review import _number

_HEADER = re.compile(
    r'<svg xmlns="http://www.w3.org/2000/svg" width="([1-9]\d{0,4})" '
    r'height="([1-9]\d{0,4})" fill-rule="evenodd">'
)
_PATH = re.compile(
    r'<path(?: id="(?:body|[br]\d+)")? fill="#([a-f0-9]{6}|[a-f0-9]{3})" '
    r'd="(M[0-9HVMZhlv -]+Z)"/>'
)
_CLIP = re.compile(r'<path d="M\d+ \d+H\d+V\d+H\d+Z"/>')
_VIEW = re.compile(
    r'<view id="([a-z0-9]+(?:_[a-z0-9]+)*)-([1-9]\d?)" '
    r'viewBox="(\d{1,5}) (\d{1,5}) (\d{1,5}) (\d{1,5})"/>'
)
_START = '<defs><clipPath id="roi">'
_END = "</clipPath></defs>"
_GROUP = '<g clip-path="url(#roi)">'
_MAX = 2**20


def _header(svg):
    if (
        type(svg) is not str
        or len(svg) > _MAX
        or not svg.isascii()
        or not (head := _HEADER.match(svg))
    ):
        raise ResearchGitError("expected a bounded ASCII path drawing")
    return head[0], int(head[1]), int(head[2])


def _drawing(body):
    # No scripts, external resources, opaque payloads or arbitrary attributes.
    parts = []
    pos = 0
    clipped = body.startswith(_START)
    if clipped:
        pos = len(_START)
        while m := _CLIP.match(body, pos):
            pos = m.end()
        if pos == len(_START) or not body.startswith(_END, pos):
            raise ResearchGitError("expected rectangular clip paths")
        pos += len(_END)
        parts.append(body[:pos])
    for group in range(1 + int(clipped)):
        if group:
            if not body.startswith(_GROUP, pos):
                raise ResearchGitError("missing repair layer")
            pos += len(_GROUP)
            parts.append(_GROUP)
        start = pos
        while m := _PATH.match(body, pos):
            color, d = m.groups()
            if len(color) == 6 and color[::2] == color[1::2]:
                color = color[::2]
            parts.append(f'<path fill="#{color}" d="{d}"/>')
            pos = m.end()
        if pos == start:
            raise ResearchGitError("empty drawing layer")
    suffix = ("</g>" if clipped else "") + "</svg>"
    if body[pos:] != suffix:
        raise ResearchGitError("unexpected SVG content")
    return "".join(parts) + suffix


def _object(obj, width, height):
    _fields(obj, "label", "box", "confidence")
    label, box, confidence = obj["label"], obj["box"], obj["confidence"]
    if not (
        type(label) is str
        and len(label) <= 48
        and re.fullmatch(r"[a-z0-9]+(?: [a-z0-9]+)*", label)
        and type(box) is list
        and len(box) == 4
        and all(type(x) is int for x in box)
        and 0 <= box[0] < box[2] <= width
        and 0 <= box[1] < box[3] <= height
        and _number(confidence, 1)
    ):
        raise ResearchGitError("invalid SVG object")
    x, y, r, b = box
    return (-(r - x) * (b - y) * confidence, label, (x, y, r - x, b - y))


def _tags(views):
    if not views:
        return ""
    title = ", ".join(dict.fromkeys(label for label, _ in views))
    parts = [f"<title>{title}</title>"]
    for j, (label, (x, y, w, h)) in enumerate(views, 1):
        name = label.replace(" ", "_")
        parts.append(f'<view id="{name}-{j}" viewBox="{x} {y} {w} {h}"/>')
    return "".join(parts)


def encode_semantic_svg(svg, objects, *, byte_cap):
    """Drop temporary path IDs, shorten exact colors and fit whole named views.

    Capacity is in bytes of the standalone SVG, not just the path strings.
    An unconfirmed or unaffordable label is never fabricated. Compare the
    decoded object count with the input count to track omissions explicitly.
    """
    head, w, h = _header(svg)
    if (
        type(byte_cap) is not int
        or not 1 <= byte_cap <= _MAX
        or type(objects) is not list
        or len(objects) > 32
    ):
        raise ResearchGitError("invalid SVG budget or object list")
    drawing = _drawing(svg[len(head) :])
    available = byte_cap - len(head) - len(drawing)
    if available < 0:
        raise ResearchGitError("drawing exceeds SVG byte cap")
    views = []
    for _, label, box in sorted(_object(r, w, h) for r in objects):
        if (label, box) not in views and len(
            _tags(views + [(label, box)])
        ) <= available:
            views.append((label, box))
    return head + _tags(views) + drawing


def read_semantic_svg(svg):
    """Read region labels and exclusive XYXY boxes directly from emitted code."""
    head, width, height = _header(svg)
    pos = len(head)
    views = []
    objects = []
    if svg.startswith("<title>", pos):
        end = svg.find("</title>", pos)
        if end < 0:
            raise ResearchGitError("invalid SVG title")
        pos = end + len("</title>")
        while m := _VIEW.match(svg, pos):
            label = m[1].replace("_", " ")
            x, y, w, h = map(int, m.groups()[2:])
            box = [x, y, x + w, y + h]
            _object(dict(label=label, box=box, confidence=1), width, height)
            if len(views) >= 32 or (label, (x, y, w, h)) in views:
                raise ResearchGitError("invalid SVG views")
            views.append((label, (x, y, w, h)))
            objects.append(dict(label=label, box=box, view_id=f"{m[1]}-{m[2]}"))
            pos = m.end()
    if svg[len(head) : pos] != _tags(views) or svg[pos:] != _drawing(svg[pos:]):
        raise ResearchGitError("noncanonical semantic drawing")
    return dict(width=width, height=height, bytes=len(svg), objects=objects)

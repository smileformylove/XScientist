"""Validate open research designs before a host spends an experiment budget.

Formulas are inert data. The structural identity ignores spelling, grouping and
numeric formatting differences in the same expression tree. It does not prove
algebraic equivalence, function purity, feasibility or that a trial was run.
Hosts must bind symbols to their own reviewed operations and check the domain
of each expression. Never pass proposal text to a Python evaluator.
"""

from __future__ import annotations

import ast
import re

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError

_KIND = "xscientist.research-proposal.v1"
_MAX_REPORTS = 128
_BINDINGS = ("parent", "baseline", "metric", "stratum")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/+-]{0,95}")
_SYMBOL = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")
_FORMULA = re.compile(r"[A-Za-z0-9_ .,+*/()-]{1,512}")
# Keep the grammar independent of host-specific additions to builtins.
_RESERVED_CALLS = frozenset(
    "breakpoint compile delattr dir eval exec exit getattr globals help input "
    "locals open print quit setattr vars".split()
)


def _fields(row, *fields):
    if type(row) is not dict or len(row) != len(fields) or set(row) != set(fields):
        raise ResearchGitError(f"expected exactly the fields {', '.join(fields)}")


def _number(value):
    return type(value) in (int, float) and -(2**53) < value < 2**53


def _tree(node):
    """Map a bounded mathematical AST to portable JSON, without evaluation."""
    if isinstance(node, ast.Constant) and _number(node.value):
        return node.value
    if isinstance(node, ast.Name) and _SYMBOL.fullmatch(node.id):
        return node.id
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        child = _tree(node.operand)
        if isinstance(node.op, ast.UAdd):
            return child
        return -child if _number(child) else ["negate", child]
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
    ):
        right = _tree(node.right)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ResearchGitError("invalid formula with literal zero denominator")
        return [type(node.op).__name__, _tree(node.left), right]
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id not in _RESERVED_CALLS
        and not node.keywords
        and 1 <= len(node.args) <= 8
    ):
        return ["call", _tree(node.func), *map(_tree, node.args)]
    raise ValueError("unsupported mathematical expression")


def _formulas(values):
    if type(values) is not dict or not 1 <= len(values) <= 16:
        raise ResearchGitError("expected 1 to 16 named formulas")
    result = {}
    for key, text in values.items():
        if type(key) is not str or not _NAME.fullmatch(key):
            raise ResearchGitError("invalid component name")
        try:
            if type(text) is not str or not _FORMULA.fullmatch(text):
                raise ValueError
            tree = ast.parse(text.strip(), mode="eval")
            if sum(1 for _ in ast.walk(tree)) > 96:
                raise ValueError
            result[key] = digest(_tree(tree.body))
        except (ValueError, SyntaxError, OverflowError, RecursionError):
            raise ResearchGitError(
                f"invalid formula for {key}. Use arithmetic and named functions "
                "within 512 characters and 96 syntax nodes"
            ) from None
    return result


def _parent(context):
    _fields(context, *_BINDINGS, "direction", "min_gain", "components")
    for name in _BINDINGS:
        if type(context[name]) is not str or not _NAME.fullmatch(context[name]):
            raise ResearchGitError(f"invalid proposal context {name}")
    if type(context["direction"]) is not str or context["direction"] not in (
        "maximize",
        "minimize",
    ):
        raise ResearchGitError("expected maximize or minimize")
    if not _number(context["min_gain"]) or context["min_gain"] < 0:
        raise ResearchGitError("expected finite nonnegative min_gain below 2**53")
    return _formulas(context["components"])


def validate_proposal_context(context):
    """Validate the host's design constraints and return a detached copy."""
    _parent(context)
    return dict(context, components=context["components"].copy())


def _design(proposal, context, seen, prior):
    components = _parent(context)
    _fields(proposal, *_BINDINGS, "hypothesis", "changes")
    for name in _BINDINGS:
        if type(proposal[name]) is not str or proposal[name] != context[name]:
            raise ResearchGitError(f"proposal {name} differs from locked context")
    text = proposal["hypothesis"]
    if (
        type(text) is not str
        or not 1 <= len(text) <= 1024
        or not text.strip()
        or not text.isprintable()
    ):
        raise ResearchGitError(
            "expected a single printable hypothesis up to 1024 characters"
        )
    changes = _formulas(proposal["changes"])
    if not changes.keys() <= components.keys():
        raise ResearchGitError("changes must target known parent components")
    if any(value == components[key] for key, value in changes.items()):
        raise ResearchGitError("omit unchanged components from changes")

    # Neither a new hypothesis nor a different analysis stratum creates a new
    # intervention on the same parent. Each single change is itself a design.
    def identity(delta):
        return digest([_KIND, context["parent"], components, delta])

    main = identity(changes)
    if main in seen:
        raise ResearchGitError(
            "duplicate intervention previously proposed as a main design or ablation"
        )
    ablations = []
    if len(changes) > 1:
        for name in sorted(changes):
            key = identity({name: changes[name]})
            ablations.append(
                dict(
                    changes={name: proposal["changes"][name]},
                    intervention_hash=key,
                    previously_proposed=key in seen,
                )
            )
    contrast = (
        "candidate_minus_parent"
        if context["direction"] == "maximize"
        else "parent_minus_candidate"
    )
    rule = dict(
        parent=context["parent"],
        metric=context["metric"],
        stratum=context["stratum"],
        contrast=contrast,
        threshold=context["min_gain"],
    )
    report = dict(
        protocol_kind=_KIND,
        context=dict(context, components=context["components"].copy()),
        history_hash=digest(prior),
        proposal=dict(proposal, changes=proposal["changes"].copy()),
        prediction=dict(rule, operator=">="),
        falsifier=dict(rule, operator="<"),
        intervention_hash=main,
        ablations=ablations,
    )
    return {**report, "proposal_hash": digest(report)}


def _replay(history):
    if type(history) not in (list, tuple) or len(history) > _MAX_REPORTS:
        raise ResearchGitError("expected at most 128 ordered proposal reports")
    seen, prior, validated = set(), [], []
    for item in history:
        if type(item) is not dict:
            raise ResearchGitError("invalid proposal history")
        expected = _design(item.get("proposal"), item.get("context"), seen, prior)
        # Python equality alone conflates bool and numeric JSON values.
        if item != expected or digest(item) != digest(expected):
            raise ResearchGitError("proposal history does not match replay")
        validated.append(expected)
        prior.append(expected["proposal_hash"])
        seen.add(expected["intervention_hash"])
        seen.update(a["intervention_hash"] for a in expected["ablations"])
    return validated, seen, prior


def validate_proposal_history(history):
    """Recompute an ordered design ledger. The host owns its completeness."""
    return _replay(history)[0]


def validate_research_proposal(proposal, *, context, history=()):
    """Bind a novel intervention to host criteria and derive its paired test.

    History consists of preceding full reports, including proposals with a
    different parent or stratum. Previously proposed ablations are marked so
    callers can check for applicable measurements before scheduling work.
    """
    _, seen, prior = _replay(history)
    if len(prior) == _MAX_REPORTS:
        raise ResearchGitError("proposal history has reached its 128-report limit")
    return _design(proposal, context, seen, prior)

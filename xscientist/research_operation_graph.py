"""Bounded dataflow for host-defined vector operations.

An operation graph is inert JSON. The host chooses pure, resource-bounded
operations and checks domains, dimensions, finite results and data access.
Pin the implementation versions and inputs separately from the graph hash.
"""

from __future__ import annotations

from collections import Counter

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError
from .research_proposals import _RESERVED_CALLS, _SYMBOL, _fields, _number
from .research_transfer_evaluation import _HASH, _distinct, _valid

_KIND = "xscientist.research-operation-graph.v1"


def _names(names):
    if not (
        type(names) in (list, tuple)
        and 1 <= len(names) <= 64
        and _distinct(list(names), _SYMBOL)
    ):
        raise ResearchGitError("expected 1 to 64 distinct operation graph symbols")
    return sorted(names)


def _canonical_graph(graph, inputs, arities, outputs, max_nodes):
    _fields(graph, "nodes", "outputs")
    nodes, roots = graph["nodes"], graph["outputs"]
    if type(nodes) is not list or not 1 <= len(nodes) <= max_nodes:
        raise ResearchGitError("operation graph outside node budget")
    _fields(roots, *outputs)
    aliases = set(inputs) | set(outputs)
    by_id = {}
    for node in nodes:
        _fields(node, "id", "op", "args")
        key, op, args = node["id"], node["op"], node["args"]
        if not _valid(key, _SYMBOL) or key in aliases or key in by_id:
            raise ResearchGitError("invalid or conflicting node alias")
        if not _valid(op, _SYMBOL) or op not in arities:
            raise ResearchGitError("unknown graph operation")
        if type(args) is not list or len(args) != arities[op]:
            raise ResearchGitError("invalid operation arity")
        by_id[key] = node

    # A deterministic postorder preserves shared subgraphs without expanding
    # their expression trees. The caller's intermediate names disappear.
    names = (
        f"n{i}" for i in range(len(nodes) + len(aliases)) if f"n{i}" not in aliases
    )
    ordered, resolved, visiting = [], {}, set()

    def argument(arg):
        if _number(arg):
            # Canonical JSON identifies 1 and 1.0, and also both signed zeros.
            return int(arg) if type(arg) is float and arg.is_integer() else arg
        if not _valid(arg, _SYMBOL):
            raise ResearchGitError("expected graph symbol or finite numeric literal")
        return arg if arg in inputs else visit(arg)

    def visit(key):
        if not _valid(key, _SYMBOL) or key not in by_id:
            raise ResearchGitError("unknown graph node reference")
        if key in visiting:
            raise ResearchGitError("cycle in operation graph")
        if key not in resolved:
            visiting.add(key)
            node = by_id[key]
            args = [argument(arg) for arg in node["args"]]
            visiting.remove(key)
            resolved[key] = next(names)
            ordered.append(dict(id=resolved[key], op=node["op"], args=args))
        return resolved[key]

    mapping = {name: visit(roots[name]) for name in outputs}
    if len(ordered) != len(nodes):
        raise ResearchGitError("unused nodes in operation graph")
    return dict(nodes=ordered, outputs=mapping)


def _contract(inputs, arities, outputs, max_nodes):
    inputs, outputs = _names(inputs), _names(outputs)
    if set(inputs) & set(outputs):
        raise ResearchGitError("conflicting graph input and output names")
    if type(max_nodes) is not int or not 1 <= max_nodes <= 128:
        raise ResearchGitError("expected node budget from 1 to 128")
    if not (
        type(arities) is dict
        and 1 <= len(arities) <= 64
        and all(
            _valid(k, _SYMBOL)
            and k not in _RESERVED_CALLS
            and k != "import"
            and type(n) is int
            and 1 <= n <= 16
            for k, n in arities.items()
        )
    ):
        raise ResearchGitError("expected 1 to 64 named operations of arity 1 to 16")
    return dict(
        inputs=inputs, outputs=outputs, arities=arities.copy(), max_nodes=max_nodes
    )


def validate_operation_graph(graph, *, inputs, arities, outputs, max_nodes=32):
    """Validate a graph and return a detached JSON plan in execution order.

    Each node is {"id": symbol, "op": name, "args": [symbol or number, ...]}.
    A symbol names an input or any node. The graph's outputs map host output
    names to node IDs. The host supplies input/output name sequences and a
    map from operation name to fixed positional arity. The hash binds this
    contract and the graph independently of node aliases and declaration order.
    """
    contract = _contract(inputs, arities, outputs, max_nodes)
    plan = dict(
        protocol_kind=_KIND,
        **contract,
        graph=_canonical_graph(graph, **contract),
    )
    return {**plan, "graph_hash": digest(plan)}


def execute_operation_graph(plan, values, *, operations, expected_graph_hash):
    """Recheck a pinned graph, then dispatch each node once to trusted callables.

    Both dictionaries must match the locked names exactly. Values and results
    stay local. Operations receive positional arguments and may reduce vectors
    to scalars or broadcast them back into later calculations.
    """
    _fields(
        plan,
        "protocol_kind",
        "inputs",
        "outputs",
        "arities",
        "max_nodes",
        "graph",
        "graph_hash",
    )
    checked = validate_operation_graph(
        plan["graph"],
        inputs=plan["inputs"],
        outputs=plan["outputs"],
        arities=plan["arities"],
        max_nodes=plan["max_nodes"],
    )
    if (
        not _valid(expected_graph_hash, _HASH)
        or not _valid(plan["graph_hash"], _HASH)
        or plan["protocol_kind"] != _KIND
        or plan["graph_hash"] != expected_graph_hash
        or checked["graph_hash"] != expected_graph_hash
    ):
        raise ResearchGitError("operation graph hash mismatch")
    _fields(values, *checked["inputs"])
    _fields(operations, *checked["arities"])
    if not all(map(callable, operations.values())):
        raise ResearchGitError("expected callable graph operations")
    bindings, registry = values.copy(), operations.copy()
    graph = checked["graph"]
    # Retain shared vectors only through their final consumer. A layer may
    # otherwise keep an entire stack of full-resolution images alive.
    uses = Counter(graph["outputs"].values())
    uses.update(
        arg for node in graph["nodes"] for arg in node["args"] if type(arg) is str
    )
    for node in graph["nodes"]:
        args = [bindings[arg] if type(arg) is str else arg for arg in node["args"]]
        try:
            bindings[node["id"]] = registry[node["op"]](*args)
        except Exception:
            raise ResearchGitError(
                f"graph operation failed at {node['id']} ({node['op']})"
            ) from None
        del args
        for arg in node["args"]:
            if type(arg) is str:
                uses[arg] -= 1
                if not uses[arg]:
                    del bindings[arg]
    return {name: bindings[key] for name, key in graph["outputs"].items()}

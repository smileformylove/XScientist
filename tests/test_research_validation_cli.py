"""Exercise route locking and semantic checks through the research CLI."""

import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_asset_reuse import _close_rivals, _spec, _task
from tests.test_research_reuse_risk import _trial
from tests.test_research_workflow import _repo
from xscientist.research_asset_reuse import record_reuse_evidence
from xscientist.research_cli import main


def _file(path, value):
    path.write_text(json.dumps(value))
    return str(path)


@pytest.fixture
def run(capsys):
    def invoke(*args, code=0):
        capsys.readouterr()
        actual = main(["methods", *args, "--json"])
        output = capsys.readouterr()
        assert actual == code, output
        if code == 2:
            assert not output.out and output.err
            return output.err
        return json.loads(output.out)

    return invoke


def test_committed_reuse_lock_feeds_contribution_evaluate(run, tmp_path):
    repo = _repo(tmp_path)
    spec = _spec()
    evidence = [
        record_reuse_evidence(repo, dict(spec, examples=examples))["evidence_id"]
        for examples in (spec["examples"][:5], spec["examples"][5:])
    ]
    tasks = _file(tmp_path / "tasks.json", [_task(20)])
    args = [
        "reuse-lock",
        "--repo",
        str(repo.path),
        "--tasks",
        tasks,
        "--evidence-id",
        evidence[0],
        "--evidence-id",
        evidence[1],
    ]
    assert "committed" in run(*args, code=2)
    repo.commit(stage="experiment", subject="Independent paired trials")
    plan = run(*args)
    detail = run(*args, "--explain")
    assert detail["protocol"] == plan
    assert detail["provenance"]["head"] == repo.status()["head"]
    assert detail["decisions"][digest(20)]["selected"] == "expert"
    assert run(*args, "--min-gain", "5")["tasks"][0]["selected"] == "control"
    scores = [
        dict(method=name, score=score, source_hash=digest(20))
        for name, score in (("control", 21), ("general", 22), ("expert", 24))
    ]
    report = run(
        "contribution-evaluate",
        "--protocol",
        _file(tmp_path / "plan.json", plan),
        "--protocol-hash",
        plan["protocol_hash"],
        "--scores",
        _file(tmp_path / "scores.json", scores),
    )
    assert report["vs_global"]["macro_delta"] == 2
    assert report["assets"]["expert"]["realized"]["macro_delta"] == 2
    earlier = run(*args[:-2], "--explain")
    compare = [
        "reuse-growth",
        "--earlier",
        _file(tmp_path / "earlier.json", earlier),
        "--later",
        _file(tmp_path / "later.json", detail),
        "--scores",
        str(tmp_path / "scores.json"),
        "--earlier-hash",
        earlier["protocol"]["protocol_hash"],
        "--later-hash",
        plan["protocol_hash"],
    ]
    growth = run(*compare)
    assert growth["recommendation"] == "retain_incumbent"
    assert growth["changed_routes"] == 0
    assert growth["vs_earlier"]["ties"] == 1
    run(*compare[:-1], digest("wrong pin"), code=2)
    _file(tmp_path / "tasks.json", [dict(_task(20), scores={})])
    run(*args, code=2)
    assert repo.status()["worktree_clean"]


def test_reuse_lock_guard_changes_route_and_audits_removals(run, tmp_path):
    repo = _repo(tmp_path)
    receipt = record_reuse_evidence(repo, _close_rivals())
    repo.commit(
        stage="experiment", subject="Compare near-tied local and pooled methods"
    )
    flags = [
        "reuse-lock",
        "--repo",
        str(repo.path),
        "--evidence-id",
        receipt["evidence_id"],
        "--tasks",
        _file(tmp_path / "tasks.json", [_task(20)]),
        "--min-gain",
        "0.1",
    ]
    plain = run(*flags)
    assert plain["tasks"][0]["selected"] == "expert"
    guarded = run(*flags, "--guard-negative-transfer")
    assert guarded["tasks"][0]["selected"] == "general"
    assert guarded["protocol_hash"] != plain["protocol_hash"]
    full = run(*flags, "--guard-negative-transfer", "--explain")
    assert full["protocol"] == guarded
    assert full["policy"]["guard_negative_transfer"] is True
    audit = full["decisions"][digest(20)]["guard"]
    assert audit["reason"] == "vs_global_unstable_gain"
    assert audit["without"]["general"]["selected"] == "expert"


@pytest.mark.parametrize(
    "first,second",
    [
        ("--guard-negative-transfer", "--risk-policy"),
        ("--guard-negative-transfer", "--adaptive-risk"),
        ("--risk-policy", "--adaptive-risk"),
    ],
)
def test_reuse_policy_flags_are_mutually_exclusive(capsys, first, second):
    with pytest.raises(SystemExit) as error:
        main(
            [
                "methods",
                "reuse-lock",
                "--tasks",
                "tasks.json",
                "--evidence-id",
                "sample",
                first,
                second,
            ]
        )
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert first in message and second in message


def test_risk_policy_cli_explains_scores_and_audits_matched_snapshots(run, tmp_path):
    repo = _repo(tmp_path)
    spec = _trial([6, 6, -1, -1, -1])
    refs = [
        record_reuse_evidence(repo, dict(spec, examples=rows))["evidence_id"]
        for rows in (spec["examples"][:3], spec["examples"][3:])
    ]
    repo.commit(stage="experiment", subject="Record paired outcomes for a specialist")
    lock = [
        "reuse-lock",
        "--repo",
        str(repo.path),
        "--tasks",
        _file(tmp_path / "tasks.json", [_task(20)]),
        "--evidence-id",
        refs[0],
        "--evidence-id",
        refs[1],
    ]
    plain = run(*lock, "--explain")
    guarded = run(*lock, "--guard-negative-transfer", "--explain")
    adaptive = run(*lock, "--adaptive-risk", "--explain")
    assert adaptive["policy"]["adaptive_version"] == "v1"
    assert adaptive["protocol"] == run(*lock, "--adaptive-risk")
    candidate = adaptive["decisions"][digest(20)]["guard"]["candidates"]["expert"]
    assert candidate["gain_weight"] < 1 and candidate["loss_weight"] > 1.5
    assert candidate["calibration"]["folds"] == 5
    risk = run(*lock, "--risk-policy", "--explain")
    assert risk["policy"]["risk_version"] == "v1.1"
    assert risk["protocol"] == run(*lock, "--risk-policy")
    audit = risk["decisions"][digest(20)]["guard"]
    assert audit["selected"] == "expert"
    assert audit["candidates"]["expert"]["score"] == 0.375
    assert audit["without"]["expert"]["selected"] == "control"
    earlier = run(*lock[:-2], "--risk-policy", "--explain")
    scores = [
        dict(source_hash=digest(20), method=m, score=v)
        for m, v in (("control", 10), ("expert", 8))
    ]
    common = ["--scores", _file(tmp_path / "scores.json", scores)]
    for first, second in (
        (plain, guarded),
        (plain, risk),
        (guarded, risk),
        (risk, adaptive),
    ):
        args = [
            "reuse-audit",
            *common,
            "--plain",
            _file(tmp_path / "plain.json", first),
            "--plain-hash",
            first["protocol"]["protocol_hash"],
            "--guarded",
            _file(tmp_path / "guarded.json", second),
            "--guarded-hash",
            second["protocol"]["protocol_hash"],
        ]
        result = run(*args)
        assert result["vs_plain"]["macro_delta"] == (-2 if second is risk else 0)
        assert result["scientific_promotion_allowed"] is False
        assert result.pop("report_hash") == digest(result)
    assert "pinned" in run(*args[:-1], digest(0), code=2)
    comparison = run(
        "reuse-growth",
        *common,
        "--earlier",
        _file(tmp_path / "first.json", earlier),
        "--earlier-hash",
        earlier["protocol"]["protocol_hash"],
        "--later",
        _file(tmp_path / "last.json", risk),
        "--later-hash",
        risk["protocol"]["protocol_hash"],
    )
    assert comparison["later_learning_sources"] == 5


def test_invalid_local_checkpoint_or_ambiguous_json(run, tmp_path):
    path = tmp_path / "target.json"
    path.write_text('{"targets":0,"targets":1}')
    flags = ["semantic-lock", "--spec", str(path), "--weights"]
    assert "semantic criteria" in run(*flags, "no.pth", code=2)
    path.write_text("{}")
    assert "local" in run(*flags, "https://example.invalid/model", code=2)
    weights = tmp_path / "bad.pth"
    weights.write_bytes(b"wrong")
    assert "COCO V1" in run(*flags, str(weights), code=2)


def test_semantic_and_joint_review_require_independent_pins(run, tmp_path, monkeypatch):
    from tests.test_research_visual_measurement import _case
    from xscientist import research_visual_semantics

    review_spec, images = _case(tmp_path)
    spec = {k: v for k, v in review_spec.items() if k.endswith("_hash")}
    spec.update(
        targets=[dict(part="spoon", label="spoon")], min_confidence=0.5, min_iou=0.4
    )
    coords = review_spec["regions"]["spoon"]
    hits = [dict(label="spoon", confidence=0.9, box=coords["part_box"])]

    def detect(image):
        return hits

    detect.detector_hash = digest("test detector")

    def load(path):
        assert path == "verified.pth"
        return detect

    monkeypatch.setattr(research_visual_semantics, "ssdlite_detector", load)
    weights = ["--weights", "verified.pth"]
    plan = run(
        "semantic-lock", "--spec", _file(tmp_path / "targets.json", spec), *weights
    )
    assert plan["detector_hash"] == detect.detector_hash
    manifest = tmp_path / "images.json"
    _file(
        manifest, {name: images[name] for name in ("source", "baseline", "candidate")}
    )
    flags = [
        "semantic-evaluate",
        *weights,
        "--images",
        str(manifest),
        "--protocol",
        _file(tmp_path / "protocol.json", plan),
        "--protocol-hash",
    ]
    assert "hash" in run(*flags, digest("wrong"), code=2)
    flags.append(plan["protocol_hash"])
    report = run(*flags)
    assert report["decision"] == "matched"
    assert report.pop("report_hash") == digest(report)
    assert "together" in run(*flags, "--review-hash", digest("unused"), code=2)
    review = run("visual-lock", "--spec", _file(tmp_path / "review.json", review_spec))
    edit = images.pop("parts")[0]
    edit.pop("present")
    images["edits"] = [edit]
    _file(manifest, images)
    joint = [
        *flags,
        "--review-protocol",
        _file(tmp_path / "visual.json", review),
        "--review-hash",
    ]
    assert "hash" in run(*joint, digest("wrong"), code=2)
    joint.append(review["protocol_hash"])
    assert run(*joint)["decision"] == "candidate_for_review"
    hits.clear()
    assert run(*joint, code=3)["decision"] == "needs_evidence"
    _file(
        manifest, {name: images[name] for name in ("source", "baseline", "candidate")}
    )
    assert run(*flags, code=3)["decision"] == "needs_evidence"


def test_increment_routes_are_frozen_and_audited_from_cli(run, tmp_path):
    from tests.test_research_incremental_reuse import _prepare, _row
    from xscientist.research_incremental_reuse import lock_incremental_reuse

    examples = [_row(i, i // 6, 0.2 if i < 6 else -5) for i in range(12)]
    ctx = _prepare(tmp_path, examples, [_task(20), _task(21)])
    obj = _file(tmp_path / "objective.json", ctx["obj"])
    args = [
        "increment-lock",
        "--objective",
        obj,
        "--tasks",
        _file(tmp_path / "tasks.json", ctx["tasks"]),
        "--snapshot",
        _file(tmp_path / "snapshot.json", ctx["snapshot"]),
        "--examples",
        _file(tmp_path / "outcomes.json", examples),
        "--protocol-hash",
        ctx["expected_hash"],
    ]
    plan = run(*args)
    assert plan == lock_incremental_reuse(**ctx)
    run(*args[:-1], digest("other"), code=2)
    audit = [
        "increment-audit",
        "--objective",
        obj,
        "--plan",
        _file(tmp_path / "plan.json", plan),
        "--holdouts",
        _file(tmp_path / "holdouts.json", [_row(20, 0, 1), _row(21, 0, -1)]),
        "--plan-hash",
        plan["plan_hash"],
    ]
    report = run(*audit)
    assert report["routing"]["introduced_harm"] == report["routing"]["recovered"] == 1
    run(*audit[:-1], digest("wrong plan"), code=2)


def test_invent_geometry_from_failure_file(run, tmp_path, monkeypatch):
    from tests.test_research_image_representation import _program
    from xscientist import research_proposal_agent

    def respond(system, request, format):
        assert request["failures"] == {"miss": 3}
        assert request["prior"] == []
        assert format["json_schema"]["strict"]
        return json.dumps(
            dict(result=dict(hypothesis="Improve edges", program=_program()))
        )

    monkeypatch.setattr(
        research_proposal_agent, "proposal_responder", lambda m: respond
    )
    result = run(
        "representation-propose",
        "--model",
        "stub",
        "--brief",
        "Fit residuals",
        "--failures",
        _file(tmp_path / "failure.json", {"miss": 3}),
    )
    assert result["program"] == _program()
    assert not result["scientific_promotion_allowed"]


def test_read_hidden_object_ownership(run, tmp_path):
    f = tmp_path / "scene.svg"
    f.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="6" height="8" fill-rule="evenodd">'
        '<title>lamp</title><view id="lamp-1" viewBox="0 0 6 8" data-paths="0"/>'
        '<path fill="none" d="M0 0H6V8H0Z"/></svg>'
    )
    info = run("svg-inspect", "--file", str(f), "--objects")
    assert info["objects"][0]["paths"] == [0]
    assert info["objects"][0]["hidden"] is True
    run("svg-inspect", "--file", str(f), code=2)


@pytest.mark.parametrize("command", ["increment-lock", "increment-audit"])
@pytest.mark.parametrize("other", ["--counterfactual", "--joint-cost"])
def test_semantic_risk_has_one_policy_per_command(capsys, command, other):
    with pytest.raises(SystemExit) as error:
        main(["methods", command, other, "--semantic-risk"])
    assert error.value.code == 2
    message = capsys.readouterr().err.strip().splitlines()[-1]
    assert "--semantic-risk" in message and other in message


@pytest.mark.parametrize(
    "mode", ["--counterfactual", "--joint-cost", "--semantic-risk"]
)
def test_counterfactual_cli_requires_consistent_policy(run, tmp_path, mode):
    from tests.test_research_counterfactual_reuse import _row
    from tests.test_research_incremental_reuse import _prepare

    examples = [_row(i, i // 6) for i in range(12)]
    ctx = _prepare(tmp_path, examples, [_task(20)])
    obj = _file(tmp_path / "objective.json", ctx["obj"])
    plan = run(
        "increment-lock",
        mode,
        "--objective",
        obj,
        "--tasks",
        _file(tmp_path / "tasks.json", ctx["tasks"]),
        "--examples",
        _file(tmp_path / "examples.json", examples),
        "--snapshot",
        _file(tmp_path / "snapshot.json", ctx["snapshot"]),
        "--protocol-hash",
        ctx["expected_hash"],
    )
    args = [
        "increment-audit",
        "--objective",
        obj,
        "--plan",
        _file(tmp_path / "pin.json", plan),
        "--holdouts",
        _file(tmp_path / "outcomes.json", [_row(20)]),
        "--plan-hash",
        plan["plan_hash"],
    ]
    out = run(*args, mode)
    assert out["plan_hash"] == plan["plan_hash"]
    assert not out["scientific_promotion_allowed"]
    if mode == "--joint-cost":
        assert out["costs"]["selected"]["harm"] == 0
        assert "counterfactual_hash" in out
    if mode == "--semantic-risk":
        assert plan["calibration"]["policy_kind"] == "xscientist.semantic-reuse-cost.v1"
        assert out["policy_kind"] == plan["calibration"]["policy_kind"]
        assert out["semantic_audit"]["sources"] == 1
        assert (
            out["semantic_audit"]["by_source"][digest(20)]["strict"]["method"]
            == "compact"
        )
        run(*args, "--joint-cost", code=2)
    else:
        run(*args, "--semantic-risk", code=2)
    assert out["routing"]["selected"]["joint_wins"] == 1
    assert "leader" in out["by_source"][digest(20)]["alternatives"]
    assert "hash" in run(*args[:-1], digest("untrusted"), mode, code=2)
    run(*args, code=2)


@pytest.mark.parametrize("mode", ["--allocate", "--hierarchy"])
def test_global_vector_propose_and_allocate_cli(run, tmp_path, monkeypatch, mode):
    pytest.importorskip("numpy")
    if mode == "--hierarchy":
        from tests.test_research_vector_hierarchy import _spec as proposal
    else:
        from tests.test_research_vector_design import proposal
    from tests.test_research_vector_allocation import variant
    from xscientist import research_proposal_agent

    def respond(system, req, fmt):
        assert fmt["json_schema"]["name"] == "vector_design"
        return json.dumps(
            dict(result=dict(hypothesis="Allocate to edges", program=proposal()))
        )

    monkeypatch.setattr(
        research_proposal_agent, "proposal_responder", lambda m: respond
    )
    plan = run(
        "representation-propose",
        mode,
        "--model",
        "stub",
        "--brief",
        "fit",
        "--failures",
        _file(tmp_path / "obs.json", {"loss": 1}),
    )
    args = [
        "vector-allocate",
        "--design",
        _file(tmp_path / "choice.json", plan),
        "--groups",
        _file(
            tmp_path / "paths.json", [[variant(20, 10), variant(9, 8)], [variant(8, 7)]]
        ),
        "--budget",
        "21",
        "--design-hash",
        plan["design_hash"],
    ]
    result = run(*args)
    assert result["selected"] == [1, 0]
    assert result["bytes"] == 17
    run(*args[:-1], digest("stale"), code=2)


def test_inspect_masked_scene(run, tmp_path):
    from tests.test_research_scene_graph import build, A, np

    mask = np.zeros((16, 24), bool)
    mask[3:7, 2:8] = True
    scene = build({A: mask})
    f = tmp_path / "a.svg"
    f.write_text(scene["svg"])
    result = run("svg-inspect", "--scene", "--file", str(f))
    assert result["objects"][0]["layer_pixels"] == 24
    assert result["background_pixels"] == 16 * 24 - 24


def test_delivery_select_requires_external_pins(run, tmp_path):
    from tests.test_research_delivery_budget import _case
    from xscientist.research_delivery_budget import select_delivery

    data = _case(tmp_path)
    expected = select_delivery(**data)
    policy, protocol = data.pop("expected_policy_hash"), data.pop(
        "expected_protocol_hash"
    )
    args = [
        "delivery-select",
        "--policy-hash",
        policy,
        "--protocol-hash",
        protocol,
        "--evidence",
    ]
    path = _file(tmp_path / "delivery.json", data)
    assert run(*args, path) == expected
    run(*args[:4], digest("stale"), "--evidence", path, code=2)
    run(
        *args,
        _file(tmp_path / "tainted.json", dict(data, expected_policy_hash=policy)),
        code=2,
    )

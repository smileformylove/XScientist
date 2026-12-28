"""Transfer commands read local JSON. Only the trial writes study objects."""

import json

from tests.test_research_trials import OPTIONS, _evaluate, _repo
from tests.test_research_transfer_evaluation import _trial
from xscientist.research_cli import main


def test_profile_learn_and_deploy(tmp_path, capsys):
    repo = _repo(tmp_path)
    training = tmp_path / "training.json"
    profile = tmp_path / "profile.json"
    training.write_text(json.dumps({"features": [[1, 0], [0, 1]], "labels": [0, 1]}))
    source = ["--source-hash", OPTIONS["source_hash"]]
    capsys.readouterr()
    assert (
        main(
            [
                "methods",
                "profile",
                "--training",
                str(training),
                "--modality",
                "video",
                "--baseline",
                "lr",
                *source,
            ]
        )
        == 0
    )
    profile.write_text(capsys.readouterr().out)
    flags = [
        "--repo",
        str(repo.path),
        "--domain",
        OPTIONS["domain"],
        *source,
        "--method",
        "tree",
        "--profile",
        str(profile),
        "--memory",
        "conditional",
    ]
    assert main(["methods", "rank", *flags, "--phase", "deploy"]) == 0
    assert json.loads(capsys.readouterr().out)["selected"] == "lr"
    assert main(["methods", "rank", *flags, "--budget", "0"]) == 3
    assert json.loads(capsys.readouterr().out)["action"] == "wait"
    assert main(["methods", "rank", *flags]) == 0
    plan = json.loads(capsys.readouterr().out)
    pairs = tmp_path / "pairs.json"
    pairs.write_text(json.dumps(_evaluate("tree")))
    assert (
        main(
            [
                "methods",
                "trial",
                *flags,
                "--observations",
                str(pairs),
                "--quality",
                "1",
                "--decision-hash",
                plan["decision_hash"],
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["decision"] == plan
    profile.write_text("null")
    assert main(["methods", "rank", *flags]) != 0


def test_freeze_and_verify(tmp_path, capsys):
    steps, scores = _trial()
    checkpoints, values, plan = [tmp_path / p for p in ("steps", "scores", "lock")]
    checkpoints.write_text(json.dumps(steps))
    values.write_text(json.dumps(scores))
    assert main(["methods", "lock", "--checkpoints", str(checkpoints)]) == 0
    raw = capsys.readouterr().out
    plan.write_text(raw)
    args = [
        "methods",
        "evaluate",
        "--protocol",
        str(plan),
        "--scores",
        str(values),
        "--protocol-hash",
        json.loads(raw)["protocol_hash"],
    ]
    assert main(args) == 0
    assert (
        json.loads(capsys.readouterr().out)["recommendation"] == "candidate_for_review"
    )
    assert main([*args[:-1], "untrusted"]) != 0

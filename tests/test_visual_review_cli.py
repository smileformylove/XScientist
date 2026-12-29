import json

from tests.test_research_visual_review import _scene
from xscientist.research_cli import main


def test_review_success_requires_both_semantics_and_fidelity(tmp_path, capsys):
    spec, observations = _scene()
    criteria, locked, data = [tmp_path / n for n in ("spec", "protocol", "data")]
    criteria.write_text(json.dumps(spec))
    assert main(["methods", "visual-lock", "--spec", str(criteria)]) == 0
    raw = capsys.readouterr().out
    locked.write_text(raw)
    command = [
        "methods",
        "visual-evaluate",
        "--protocol",
        str(locked),
        "--protocol-hash",
        json.loads(raw)["protocol_hash"],
    ]
    data.write_text(json.dumps(observations))
    assert main([*command, "--observations", str(data)]) == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "candidate_for_review"
    for parts, expected in [
        ([], "needs_evidence"),
        ([dict(part="spoon", present=False)], "reject"),
    ]:
        data.write_text(json.dumps(dict(observations, parts=parts)))
        assert main([*command, "--observations", str(data)]) == 3
        assert json.loads(capsys.readouterr().out)["decision"] == expected
    assert main([*command, "--images", str(data)]) == 2

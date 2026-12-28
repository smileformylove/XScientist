"""A coordinator cannot rebill a completed inspection or expose hidden transcripts."""

import json

from tests.test_video_inspection import provider
from tests.test_video_retrieval import import_text, study
from tests.test_video_workflow import (
    _inspect,
    _review,
    pixel_reader,
    pillow_image,
    video_file,
)
from xscientist.video_evidence import TIME_ORIGIN
from xscientist.video_workflow import _inspection_signature


def test_repeat_stops_before_a_second_charge_and_ungranted_text_is_hidden(
    study, pixel_reader, tmp_path
):
    repo, asset = study
    secret = "flash in restricted transcript"
    index = import_text(
        tmp_path,
        repo,
        asset,
        body={
            "time_origin": TIME_ORIGIN,
            "segments": [{"start_seconds": 0, "end_seconds": 1, "text": secret}],
        },
    )["object"].object_id

    def respond(role, prompt, request):
        decision = _inspect(asset, frames=3)
        if request["video"]["results"]:
            decision["arguments"].update(
                query="  flash ", start_seconds=0.0, end_seconds=4.0, max_decodes=0
            )
        return decision

    result = _review(study, pixel_reader, respond)
    assert result["status"] == "blocked"
    assert "already completed" in result["reason"]
    [completed] = result["video"]["results"]
    assert completed["status"] == "completed"
    assert result["video"]["remaining_calls"] == 1
    assert result["video"]["remaining_decodes"] == 1
    call = pixel_reader.chat.completions.create
    call.assert_called_once()
    prompt = json.dumps(call.call_args.kwargs["messages"])
    assert secret not in prompt and index not in prompt


def test_changed_region_or_frame_schedule_still_allows_review():
    args = _inspect("asset", frames=3)["arguments"]
    key = _inspection_signature(args)
    assert key != _inspection_signature(dict(args, max_frames=4))
    assert key != _inspection_signature(
        dict(args, roi=dict(x=0, y=0, width=0.5, height=1))
    )
    assert key != _inspection_signature(dict(args, event_index_id="event"))
    assert key != _inspection_signature(dict(args, start_seconds=0.05))

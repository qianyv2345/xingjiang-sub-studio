import hashlib
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest

from drama_studio.bridge.jobs import validate
from drama_studio.bridge.receipts import deliver_bound_subtitle
from drama_studio.models import SubtitleCue
from drama_studio.nlp.srt_io import frame_aligned_cues


def test_bound_subtitles_only_and_replay_after_response_loss(tmp_path):
    srt = tmp_path / "第1集.srt"
    srt.write_text("1\n00:00:02,000 --> 00:00:03,000\n字幕\n", encoding="utf8")
    digest = hashlib.sha256(srt.read_bytes()).hexdigest()
    received = []

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append(body)
            if len(received) == 1:
                self.close_connection = True
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(dict(protocol=2, ok=True, job_id=body["job_id"],
                                             sha256=digest, state="waiting_manual")).encode())

    with HTTPServer(("127.0.0.1", 0), Receiver) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            binding = dict(render_job_id="native", bin_id="bin", track=1, track_name="ST",
                           origin=90250, timeline_end=90500, render_start=90250,
                           render_end=90500, picture_signature="clips")
            result = dict(job_id="qa", project_id="project-id", timeline_id="timeline-id", episode=1,
                          frame_rate="25", timeline_start="01:00:10:00", render_binding=binding,
                          subtitle_time_base="milliseconds_from_first_video_frame",
                          files={"srt": str(srt), "wav": str(tmp_path / "human-review.wav")},
                          sha256={"srt": digest}, toolbox_port=server.server_port)
            assert deliver_bound_subtitle(result)["ok"] is False
            assert deliver_bound_subtitle(result)["state"] == "waiting_manual"
            assert received[0] == received[1]
            assert "wav" not in str(received) and received[0]["path"] == str(srt)
            request = dict(result, protocol=2, project_name="QA", episode=1, resolve_project_id="project-id",
                           video=str(srt), output_dir=str(tmp_path))
            validate(request)
            for change in ({"track": 0}, {"render_end": 99999}, {"origin": True}, {"bin_id": ""}):
                with pytest.raises(ValueError):
                    validate(dict(request, render_binding=dict(binding, **change)))
        finally:
            server.shutdown()
            thread.join()


def test_frame_grid_is_relative_and_stable_at_half_frames():
    items = [SubtitleCue(1, 2000, 2980, "一"), SubtitleCue(2, 11088, 11860, "二")]
    snapped = frame_aligned_cues(items, "25")
    assert [(c.start_ms, c.end_ms) for c in snapped] == [(2000, 3000), (11080, 11880)]
    assert 90250 + snapped[0].start_ms * 25 // 1000 == 90300
    fractional = frame_aligned_cues(items, "24000/1001")
    assert fractional[0].start_ms == 2002
    assert [c.raw_text for c in items] == [c.raw_text for c in fractional]

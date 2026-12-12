from contextlib import closing
import json
from pathlib import Path

import numpy as np
import pytest

from drama_studio.audio.edits import enhance_voice, range_gain_db
from drama_studio.bridge.jobs import JobQueue, validate
from drama_studio.config import ConfigStore
from drama_studio.gui.release_check import newer_version
from drama_studio.models import GainRange, EpisodeTask
from drama_studio.queue_session import load_session, save_session


def fake_request(tmp_path, job="test"):
    video = tmp_path / "第7集.mov"
    video.write_bytes(b"dummy input used only for queue state tests")
    return dict(
        protocol=2,
        job_id=job,
        project_id="p",
        project_name="Demo",
        timeline_id="T7",
        episode=7,
        video=str(video),
        output_dir=str(tmp_path / "out"),
        frame_rate="24000/1001",
    )


def test_submit_control_reopen_crash_recovery_and_idempotency(tmp_path, monkeypatch):
    body = fake_request(tmp_path)
    root = tmp_path / "state"
    store = ConfigStore(tmp_path / "home")
    with closing(JobQueue(root)) as queue:
        assert queue.submit(body)["state"] == "queued"
        assert queue.submit(body)["id"] == "test"
        queue.control("test", "pause")
        assert queue.run(store) is None
        queue.control("test", "resume")
        queue.control("test", "priority", 5)
        with queue.db:
            queue.db.execute("UPDATE jobs SET state='running' WHERE id='test'")
    calls = []

    def execute(b, s, progress, publishing):
        calls.append(b["job_id"])
        progress(0.5, "cached")
        publishing()
        from drama_studio.bridge.jobs import _sha

        return {
            "qc": {"status": "pass"},
            "files": {"artifact": body["video"]},
            "sha256": {"artifact": _sha(body["video"])},
        }

    monkeypatch.setattr("drama_studio.bridge.jobs.execute_job", execute)
    with closing(JobQueue(root)) as queue:
        assert queue.run(store)["state"] == "done"
        assert queue.run(store, "test")["state"] == "done"
        assert calls == ["test"]
        with pytest.raises(ValueError):
            queue.submit({**body, "timeline_id": "other"})


def test_inputs_changed_and_wrong_episode(tmp_path):
    body = fake_request(tmp_path)
    with pytest.raises(ValueError):
        validate({**body, "episode": 8})
    with closing(JobQueue(tmp_path / "state")) as queue:
        queue.submit(body)
        Path(body["video"]).write_bytes(b"edited")
        result = queue.run(ConfigStore(tmp_path / "home"))
        assert result["state"] == "failed"
        assert "已更改" in result["error"]


def test_sample_accurate_gain_and_voice_options():
    sr = 16000
    gain = range_gain_db(sr, sr, [GainRange(200, 600, -6)])
    assert not np.any(gain[:3200]) and not np.any(gain[9600:])
    assert gain[3200] == gain[9599] == 0 and gain[6000] == -6
    rng = np.random.default_rng(4)
    sig = rng.normal(0, 0.005, sr)
    mask = np.zeros(sr, dtype=bool)
    mask[5000:10500] = True
    sig[mask] += 0.2 * np.sin(np.arange(mask.sum()) * 2 * np.pi * 1000 / sr)
    after = enhance_voice(sig, sr, mask, denoise=True, presence=True)
    assert len(after) == len(sig)
    assert np.std(after[:4000]) < np.std(sig[:4000]) * 0.90
    assert np.std(after[6000:9000]) > np.std(sig[6000:9000])
    assert (
        abs(np.argmax(np.correlate(after[5100:7200], sig[5100:7200], "full")) - 2099)
        <= 1
    )


def test_desktop_queue_restores_local_gain_and_requeues_interrupted(tmp_path):
    t = EpisodeTask("ep", "第1集", "test.mov", status="running")
    t.gain_ranges = [GainRange(100, 200, 3)]
    save_session(tmp_path, "p", [t], "ep")
    tasks, current = load_session(tmp_path, "p")
    assert current == "ep" and tasks[0].status == "pending"
    assert tasks[0].gain_ranges == t.gain_ranges
    assert load_session(tmp_path, "other") == ([], "")


def test_release_versions():
    assert newer_version({"tag_name": "v1.10.0"}, "1.9.0") == "v1.10.0"
    for data in [
        {"tag_name": "v1.1.0"},
        {"tag_name": "nightly"},
        {"tag_name": "2.0rc1"},
        {"tag_name": "v3", "draft": True},
    ]:
        assert not newer_version(data, "1.1.0")


def test_atomic_job_progress_survives_a_reader_holding_the_previous_file(tmp_path):
    import threading
    from drama_studio.storage import write_json

    state = tmp_path / "progress.json"
    write_json(state, {"completed": 66})
    previous = state.open("rb")
    release_reader = threading.Timer(0.16, previous.close)
    release_reader.start()
    try:
        write_json(state, {"completed": 67})
    finally:
        release_reader.join()
        previous.close()
    assert json.loads(state.read_text(encoding="utf8")) == {"completed": 67}
    assert not list(tmp_path.glob("*.tmp"))

"""Run private, local v2 requests repeatedly in a new output folder and record batch stability."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import time

import psutil
from drama_studio.app import configure_runtime_environment
from drama_studio.bridge.jobs import JobQueue
from drama_studio.config import ConfigStore
from drama_studio.storage import write_json


def measurement(job, rss_mib):
    result = job.get("result") or {}
    return {
        "job": job["id"],
        "state": job["state"],
        "error": job["error"],
        "cache_hits": result.get("cache_hits", []),
        "seconds": result.get("elapsed_seconds"),
        "rss_mib": rss_mib,
    }


def run(manifest, output, model_dir, cycles, *, resume=False, work_cache=None):
    if cycles < 1 or not manifest:
        raise ValueError("至少需要一个请求和一轮运行")
    if resume and not (output / "state" / "jobs.sqlite3").is_file():
        raise ValueError("没有可恢复的测试任务库")
    output.mkdir(parents=True, exist_ok=resume)
    store = ConfigStore(output / "home")
    store.preferences.update(
        model_cache_dir=str(model_dir),
        work_cache_dir=str(work_cache or output / "cache"),
    )
    store.save_prefs()
    started = time.perf_counter()
    progress_file = output / "progress.json"
    previous = (
        json.loads(progress_file.read_text(encoding="utf8"))
        if resume and progress_file.exists()
        else {}
    )
    samples = {row["job"]: row for row in previous.get("jobs", [])}
    expected = {f"{r['job_id']}-{n + 1}" for n in range(cycles) for r in manifest}

    def save_progress():
        write_json(
            output / "progress.json",
            {
                "jobs": list(samples.values()),
                "elapsed_seconds": round(
                    previous.get("elapsed_seconds", 0) + time.perf_counter() - started,
                    2,
                ),
            },
        )

    process = psutil.Process()
    with closing(JobQueue(output / "state")) as queue:
        if resume and {r["id"] for r in queue.history()} != expected:
            raise ValueError("请求清单与要恢复的测试任务库不一致")
        for n in range(cycles):
            for request in manifest:
                queue.submit(
                    {
                        **request,
                        "job_id": f"{request['job_id']}-{n + 1}",
                        "output_dir": str(output / "results"),
                        "return_to_toolbox": False,
                    }
                )
        if resume:
            for row in queue.history():
                if (
                    row["state"] == "done"
                    and samples.get(row["id"], {}).get("state") != "done"
                ):
                    samples[row["id"]] = measurement(queue.status(row["id"]), None)
                elif row["state"] == "paused":
                    queue.control(row["id"], "resume")
                elif row["state"] in {"failed", "blocked", "cancelled"}:
                    queue.control(row["id"], "retry")
                    queue.control(row["id"], "priority", 100)
        while (job := queue.run(store)) is not None:
            sample = measurement(job, round(process.memory_info().rss / (1024**2), 1))
            samples[job["id"]] = sample
            save_progress()
            print(f"{len(samples)} {job['id']} {job['state']}", flush=True)
    save_progress()
    return all(r["state"] == "done" for r in samples.values()) and len(
        samples
    ) == cycles * len(manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--cycles", type=int, default=1)
    p.add_argument("--work-cache", type=Path, help="显式复用之前本机验证的阶段缓存")
    p.add_argument("--resume", action="store_true", help="重接同一份本机验证清单")
    args = p.parse_args()
    configure_runtime_environment()
    ok = run(
        json.loads(args.manifest.read_text(encoding="utf-8-sig")),
        args.out.resolve(),
        args.model_dir,
        args.cycles,
        resume=args.resume,
        work_cache=args.work_cache.resolve() if args.work_cache else None,
    )
    raise SystemExit(0 if ok else 1)

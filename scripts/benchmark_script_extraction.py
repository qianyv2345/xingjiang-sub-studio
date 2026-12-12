"""Score locally reviewed source excerpts. The private manifest stores references outside Git."""

import argparse
from collections import Counter
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import tempfile
import time

from drama_studio.nlp.script_extractor import extract_script_episodes


def evaluate(manifest):
    results = []
    started = time.perf_counter()
    for case in manifest["cases"]:
        source = Path(case["source"])
        if hashlib.sha256(source.read_bytes()).hexdigest() != case["sha256"]:
            raise ValueError(f"原文已变更，请重新核对 {case['id']}")
        if source.suffix.lower() == ".docx":
            from drama_studio.nlp.docx_reader import read_docx_lines

            lines = read_docx_lines(source)
        else:
            lines = source.read_text(encoding="utf-8-sig").splitlines()
        with tempfile.TemporaryDirectory() as folder:
            excerpt = Path(folder) / case.get("filename", "sample.txt")
            lo, hi = case["range"]
            excerpt.write_text(
                case.get("header", "") + "\n" + "\n".join(lines[lo - 1 : hi]),
                encoding="utf8",
            )
            tick = time.perf_counter()
            result = extract_script_episodes(excerpt, language=case["language"])
            episode = result.episodes.get(case["episode"])
            actual = episode.lines if episode else []
            elapsed = time.perf_counter() - tick
        expected = case["expected"]
        tp = sum((Counter(expected) & Counter(actual)).values())
        ordered = sum(
            b.size
            for b in SequenceMatcher(
                None, expected, actual, autojunk=False
            ).get_matching_blocks()
        )
        duplicates = sum(
            max(0, count - expected.count(text))
            for text, count in Counter(actual).items()
            if text in expected
        )
        results.append(
            dict(
                case=case["id"],
                reference=len(expected),
                output=len(actual),
                exact=tp,
                missed=len(expected) - tp,
                extra=len(actual) - tp,
                duplicate=duplicates,
                ordered=ordered,
                episode_ok=case["episode"] in result.available_episodes,
                ms=round(elapsed * 1000, 2),
            )
        )
    reference = sum(r["reference"] for r in results)
    output = sum(r["output"] for r in results)
    tp = sum(r["exact"] for r in results)
    return dict(
        cases=results,
        reference=reference,
        output=output,
        exact=tp,
        recall=tp / max(1, reference),
        precision=tp / max(1, output),
        elapsed_seconds=round(time.perf_counter() - started, 3),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = json.dumps(
        evaluate(json.loads(args.manifest.read_text(encoding="utf8"))),
        ensure_ascii=False,
        indent=2,
    )
    if args.out:
        args.out.write_text(report, encoding="utf8")
    else:
        print(report)

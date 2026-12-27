"""Measure the extractive baseline against the local LLM on labelled samples.

Usage: python evaluate.py [--skip-llm] [--llm-runs 2]
Writes results/benchmark.json and results/outputs.json. The *_v1 and *_v2
files in results/ are runs of earlier map prompts (see README).
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import statistics

import analysis
import llm
import summarizer

ROOT = Path(__file__).resolve().parent
SAMPLES, RESULTS = ROOT / "samples", ROOT / "results"
LIMIT = 8


def seconds(stamp):
    if stamp is None:
        return None
    total = 0.0
    for part in stamp.split(":"):
        total = total * 60 + float(part)
    return total


def mentions(text, groups):
    text = text.lower()
    return all(any(re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text)
                   for term in group) for group in groups)


def score(points, labels, tolerance):
    """Coverage of hand-labelled points, by wording and by timestamp."""
    text_hits, time_hits, both = [], [], []
    for label in labels:
        at = seconds(label["time"])
        near = [p for p in points if p["start"] is not None
                and abs(seconds(p["start"]) - at) <= tolerance]
        text_hits.append(any(mentions(p["text"], label["keywords"]) for p in points))
        time_hits.append(bool(near))
        both.append(any(mentions(p["text"], label["keywords"]) for p in near))
    return {"labels": len(labels), "covered_by_text": sum(text_hits),
            "covered_by_time": sum(time_hits), "covered_by_both": sum(both),
            "missed_by_text": [l["point"] for l, hit in zip(labels, text_hits) if not hit]}


def point_ratio(report):
    words = sum(len(p["text"].split()) for p in report["key_points"])
    return round(words / report["stats"]["words_in"], 4)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--llm-runs", type=int, default=2)
    args = parser.parse_args(argv)
    gold = json.loads((SAMPLES / "labels.json").read_text("utf-8"))
    tolerance = gold["tolerance_seconds"]
    names = [*gold["files"], "youtube_paste_repotting.txt"]
    client = None if args.skip_llm else llm.OllamaClient()
    if client:
        # Load the model before timing anything.
        client.chat_json(llm.SYSTEM, "Reply with ok=true.", {
            "type": "object", "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"]}, num_predict=20)

    files, outputs = [], {}
    for name in names:
        cues = summarizer.load_transcript(SAMPLES / name)
        labels = gold["files"].get(name)
        runs = [analysis.analyze_extractive(cues, LIMIT) for _ in range(5)]
        base = runs[0]
        entry = {
            "file": name, "cues": len(cues), "words": base["stats"]["words_in"],
            "duration_seconds": cues[-1].start_ms // 1000, "key_point_limit": LIMIT,
            "extractive": {
                "median_latency_ms": round(statistics.median(
                    r["stats"]["latency_ms"] for r in runs), 1),
                "key_points": len(base["key_points"]),
                "key_point_compression_ratio": point_ratio(base),
                "coverage": score(base["key_points"], labels, tolerance) if labels else None,
            },
        }
        outputs[name] = {"extractive": base}
        if client:
            llm_runs = [analysis.analyze_llm(cues, client, LIMIT)
                        for _ in range(args.llm_runs)]
            entry["llm"] = [{
                "latency_ms": r["stats"]["latency_ms"],
                "chunks": r["stats"]["chunks"], "llm_calls": r["stats"]["llm_calls"],
                "input_tokens": r["stats"]["input_tokens"],
                "output_tokens": r["stats"]["output_tokens"],
                "key_points": len(r["key_points"]),
                "candidate_points": r["stats"]["candidate_points"],
                "rejected_timestamps": r["stats"]["rejected_count"],
                "timestamp_validity": round(
                    r["stats"]["candidate_points"]
                    / (r["stats"]["candidate_points"] + r["stats"]["rejected_count"]), 4),
                "points_with_low_support": sum(
                    (p["support"] or 0) < 0.3 for p in r["key_points"]),
                "selection_fallback": r["stats"]["selection_fallback"],
                "key_point_compression_ratio": point_ratio(r),
                "total_compression_ratio": r["stats"]["compression_ratio"],
                "coverage": score(r["key_points"], labels, tolerance) if labels else None,
            } for r in llm_runs]
            outputs[name]["llm"] = llm_runs[0]
        files.append(entry)
        print(json.dumps(entry, indent=2), flush=True)

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": client.model if client else None, "num_ctx": llm.NUM_CTX,
        "python": platform.python_version(), "logical_cpus": os.cpu_count(),
        "tolerance_seconds": tolerance,
        "note": "Samples and labels were written by the project author. Shared "
                "development machine; other work may have been running.",
        "files": files,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    (RESULTS / "outputs.json").write_text(json.dumps(outputs, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()

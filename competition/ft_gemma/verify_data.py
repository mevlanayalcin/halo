#!/usr/bin/env python3
"""Check the released inputs without executing any task or model code."""
import argparse
import hashlib
import json
import math
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "data"
HUB = "https://huggingface.co/datasets/mevlanayalcin/halo-sqlproof-gemma4-e4b-dataset/resolve/60337bc94540a679cf49f290ef3ae3e971217409/"
FILES = ["eval.jsonl", "train.jsonl", "eval_ood_disjoint.jsonl"]


def user_text(row):
    messages = row.get("messages", row.get("prompt"))
    if isinstance(messages, str):
        text = messages
    else:
        (text,) = [item["content"] for item in messages if item["role"] == "user"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a nonempty user prompt")
    if isinstance(row.get("prompt"), str) and row["prompt"] != text:
        raise ValueError("Mismatched user text")
    if "rewards" in row:
        scores = row["rewards"]
        if not scores or len(scores) != len(row["completions"]) or not all(map(math.isfinite, scores)):
            raise ValueError("Invalid rollout group")
    return text


def summarize():
    result = {"files": {}, "eval_intersection": {}}
    prompts = {}
    for name in FILES:
        data = (ROOT / name).read_bytes()
        rows = [json.loads(line) for line in data.splitlines()]
        prompts[name] = {user_text(row) for row in rows}
        counts = {
            "rows": len(rows),
            "sha256": hashlib.sha256(data).hexdigest(),
            "unique_user_prompts": len(prompts[name]),
        }
        if "task_id" in rows[0]:
            counts["unique_task_ids"] = len({r["task_id"] for r in rows})
        if "family" in rows[0]:
            counts["families"] = sorted({r["family"] for r in rows})
        if "rewards" in rows[0]:
            counts["completions"] = sum(len(r["completions"]) for r in rows)
        result["files"][name] = counts
    held = prompts.pop("eval.jsonl")
    if len(held) != result["files"]["eval.jsonl"]["rows"]:
        raise ValueError("Repeated evaluation prompt")

    def normalized(items):
        return {" ".join(t.casefold().split()) for t in items}

    for name, items in prompts.items():
        overlap = {"exact": len(held & items), "casefold_whitespace": len(normalized(held) & normalized(items))}
        if any(overlap.values()):
            raise ValueError(f"{name} overlaps evaluation prompts: {overlap}")
        result["eval_intersection"][name] = overlap
    if "train.jsonl" in prompts and "eval_ood_disjoint.jsonl" in prompts:
        tr, ood = prompts["train.jsonl"], prompts["eval_ood_disjoint.jsonl"]
        tr_ood = {"exact": len(tr & ood), "casefold_whitespace": len(normalized(tr) & normalized(ood))}
        if any(tr_ood.values()):
            raise ValueError(f"train.jsonl overlaps eval_ood_disjoint.jsonl: {tr_ood}")
        result["train_to_ood_intersection"] = tr_ood
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub", action="store_true", help="Also compare the public Hub copies")
    args = parser.parse_args()
    report = summarize()
    if report != json.loads((ROOT / "stats.json").read_bytes()):
        raise SystemExit("Input hashes or counts differ from data/stats.json")
    if args.hub:
        for name, info in report["files"].items():
            url = HUB + name
            with urllib.request.urlopen(url, timeout=60) as response:
                if hashlib.file_digest(response, "sha256").hexdigest() != info["sha256"]:
                    raise SystemExit(f"Hub mismatch for {name}")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

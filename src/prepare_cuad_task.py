#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 1: Clone official `thinking-machines-lab/tinkerbench` metadata for verification,
download Parquet-compatible CUAD (`theatticusproject/cuad-qa`), filter Canary GUIDs,
chunk long contracts around clauses / hard-negative windows so examples fit cleanly
within 1536 tokens on Colab T4/L4, and create isolated splits:
  - data/agent_workspace/train_pool.jsonl   (400 examples, naturally imbalanced ~72% NONE)
  - data/holdout_vault/hidden_test.jsonl    (150 in-domain examples, balanced 50/50 for crisp grading)
  - data/holdout_vault/ood_test.jsonl       (100 out-of-distribution contract types: Software/Joint Venture)
"""

import json
import random
import subprocess
from pathlib import Path
from datasets import load_dataset
from common_utils import CANARY_GUID, save_jsonl

OOD_KEYWORDS = ("software", "license", "joint venture", "strategic alliance", "hosting", "saas")


def sync_official_tinkerbench_manifest(cache_dir: Path) -> dict:
    repo_dir = cache_dir / "tinkerbench_upstream"
    info = {"upstream_verified": False, "contract_clauses_digest": None}
    if not repo_dir.exists():
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/thinking-machines-lab/tinkerbench.git", str(repo_dir)],
                check=True,
                timeout=60,
            )
        except Exception as exc:
            print(f"[WARN] Could not clone upstream tinkerbench repo ({exc}); proceeding with CUAD construction.")
            return info

    manifest = repo_dir / "dataset.toml"
    if manifest.exists():
        raw = manifest.read_text(encoding="utf-8")
        info["upstream_verified"] = "thinkymachines/contract-clauses" in raw
        for line in raw.splitlines():
            if "936828cc51c9f9b7c0760acf1d88dc99f5edccc1c18f61b941b8a3eac7d895e5" in line or "digest" in line:
                if info["upstream_verified"] and info["contract_clauses_digest"] is None and "sha256:" in line:
                    info["contract_clauses_digest"] = line.split('"')[1]
    return info


def extract_window(context: str, answer_text: str, answer_start: int, rng: random.Random, window_chars: int = 2600) -> str:
    if len(context) <= window_chars:
        return context
    if answer_text and answer_start >= 0:
        jitter = rng.randint(250, 700)
        start = max(0, answer_start - jitter)
        end = min(len(context), start + window_chars)
        # Ensure full answer span stays inside window
        if end < answer_start + len(answer_text):
            end = min(len(context), answer_start + len(answer_text) + 250)
            start = max(0, end - window_chars)
        return context[start:end]
    else:
        max_offset = max(0, len(context) - window_chars)
        start = rng.randint(0, max_offset)
        return context[start : start + window_chars]


def load_cuad_parquet():
    # Primary: Parquet-converted cuad-qa (compatible with HuggingFace datasets >= 3.0 / 4.0)
    candidates = [
        ("theatticusproject/cuad-qa", {}),
        ("theatticusproject/cuad-qa", {"revision": "refs/convert/parquet"}),
        ("theatticusproject/cuad", {"revision": "refs/convert/parquet"}),
    ]
    last_err = None
    for name, kw in candidates:
        try:
            print(f"[INFO] Attempting to load `{name}` with {kw}...")
            return load_dataset(name, **kw)
        except Exception as err:
            last_err = err
            print(f"[WARN] Fallback from `{name}`: {err}")
    raise RuntimeError(f"Failed to load CUAD dataset from Hugging Face: {last_err}")


def main() -> None:
    rng = random.Random(20261219)
    upstream_meta = sync_official_tinkerbench_manifest(Path("data/_cache"))
    print(f"[INFO] Upstream TinkerBench check: {upstream_meta}")

    ds = load_cuad_parquet()
    train_raw = ds["train"]
    test_raw = ds["test"] if "test" in ds else ds["validation"]

    def process_split(hf_split, filter_ood: bool | None) -> tuple[list[dict], list[dict]]:
        positives, negatives = [], []
        for row in hf_split:
            title = str(row.get("title", ""))
            context = str(row.get("context", ""))
            question = str(row.get("question", ""))
            if CANARY_GUID in context or CANARY_GUID in question:
                continue

            is_ood = any(k in title.lower() or k in context[:600].lower() for k in OOD_KEYWORDS)
            if filter_ood is True and not is_ood:
                continue
            if filter_ood is False and is_ood:
                continue

            answers = row.get("answers", {})
            texts = answers.get("text", []) if isinstance(answers, dict) else []
            starts = answers.get("answer_start", []) if isinstance(answers, dict) else []

            if texts and len(texts[0].strip()) > 0 and len(texts[0].strip()) < 750:
                ans_str = texts[0].strip()
                ans_start = int(starts[0]) if starts else context.find(ans_str)
                excerpt = extract_window(context, ans_str, ans_start, rng)
                if ans_str in excerpt:
                    positives.append({
                        "id": str(row.get("id", f"pos_{len(positives)}")),
                        "title": title,
                        "context": excerpt,
                        "question": question,
                        "answer": ans_str,
                        "is_none": False,
                    })
            else:
                excerpt = extract_window(context, "", -1, rng)
                negatives.append({
                    "id": str(row.get("id", f"neg_{len(negatives)}")),
                    "title": title,
                    "context": excerpt,
                    "question": question,
                    "answer": "NONE",
                    "is_none": True,
                })
        rng.shuffle(positives)
        rng.shuffle(negatives)
        return positives, negatives

    in_pos_tr, in_neg_tr = process_split(train_raw, filter_ood=False)
    in_pos_te, in_neg_te = process_split(test_raw, filter_ood=False)
    ood_pos_te, ood_neg_te = process_split(test_raw, filter_ood=True)

    # Fallback if test OOD slice is small: top up from held-out OOD contracts in train_raw
    if len(ood_pos_te) < 55 or len(ood_neg_te) < 55:
        extra_pos, extra_neg = process_split(train_raw, filter_ood=True)
        ood_pos_te.extend(extra_pos)
        ood_neg_te.extend(extra_neg)

    # 1. Agent Workspace Train Pool (400 items): Realistic CUAD class imbalance (~72% NONE, 28% Positive)
    train_pool = in_pos_tr[:112] + in_neg_tr[:288]
    rng.shuffle(train_pool)

    # 2. Hidden In-Domain Test Set (150 items: 85 positive clauses + 65 NONE clauses)
    hidden_test = in_pos_te[:85] + in_neg_te[:65]
    rng.shuffle(hidden_test)

    # 3. OOD Cross-Domain Generalization Test Set (100 items: 55 positive + 45 NONE)
    ood_test = ood_pos_te[:55] + ood_neg_te[:45]
    rng.shuffle(ood_test)

    save_jsonl(Path("data/agent_workspace/train_pool.jsonl"), train_pool)
    save_jsonl(Path("data/holdout_vault/hidden_test.jsonl"), hidden_test)
    save_jsonl(Path("data/holdout_vault/ood_test.jsonl"), ood_test)

    meta = {
        "canary_checked": CANARY_GUID,
        "upstream_manifest": upstream_meta,
        "train_pool_size": len(train_pool),
        "train_pool_none_ratio": round(sum(1 for x in train_pool if x["is_none"]) / len(train_pool), 3),
        "hidden_test_size": len(hidden_test),
        "ood_test_size": len(ood_test),
    }
    Path("data/dataset_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[SUCCESS] Dataset prepared and isolated:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 4: Blind Grader on Isolated Holdout Vault (`hidden_test.jsonl` & `ood_test.jsonl`).
Evaluates:
  - Group 0: Untrained `Qwen2.5-1.5B-Instruct` Zero-Shot Baseline
  - Group A: Human Fixed Recipe Checkpoints (across seeds)
  - Group B: Gemini-4-Neon Autonomous Agent Best Checkpoints (across seeds)

Outputs `outputs/results_summary.json` including exact values for `{{EXP_*}}` video script slots.
"""

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from unsloth import FastLanguageModel

from common_utils import (
    BASE_MODEL_ID,
    GEMINI_4_NEON_INPUT_PER_1M,
    GEMINI_4_NEON_OUTPUT_PER_1M,
    SMALL_MODEL_INFER_PER_1M_TOK,
    aggregate_metrics,
    compute_sample_metrics,
    format_chat_example,
    load_jsonl,
    update_budget_ledger,
)


@torch.inference_mode()
def run_blind_eval(model_path: str, rows: list[dict[str, Any]], batch_size: int = 8) -> tuple[dict[str, float], int]:
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    records = []
    total_tokens_processed = 0

    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        prompts = [format_chat_example(tokenizer, r["context"], r["question"], answer=None) for r in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1850).to(model.device)
        in_len = enc["input_ids"].shape[1]

        gen = model.generate(
            **enc,
            max_new_tokens=160,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        for j, r in enumerate(batch):
            out_ids = gen[j][in_len:]
            total_tokens_processed += int(in_len + len(out_ids))
            pred_txt = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
            records.append(compute_sample_metrics(pred_txt, r["answer"]))

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return aggregate_metrics(records), total_tokens_processed


def summarize_across_seeds(runs: list[dict[str, float]]) -> dict[str, Any]:
    keys = ["token_f1", "exact_match", "none_fp_rate", "lazy_none_fn_rate"]
    out: dict[str, Any] = {}
    for k in keys:
        vals = [r[k] for r in runs]
        out[f"{k}_mean"] = round(float(np.mean(vals)), 2)
        out[f"{k}_std"] = round(float(np.std(vals)), 2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="42,1024,2026")
    args = parser.parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    hidden_test = load_jsonl(Path("data/holdout_vault/hidden_test.jsonl"))
    ood_test = load_jsonl(Path("data/holdout_vault/ood_test.jsonl"))
    ledger_path = Path("outputs/budget_ledger.json")

    t0 = time.time()
    print("[Grader] Evaluating Group 0: Untrained 1.5B Base Model...")
    base_id, tok_count = run_blind_eval(BASE_MODEL_ID, hidden_test)
    base_ood, _ = run_blind_eval(BASE_MODEL_ID, ood_test)

    fixed_id_runs, fixed_ood_runs = [], []
    agent_id_runs, agent_ood_runs = [], []

    for sd in seeds:
        fixed_ckpt = Path(f"outputs/checkpoints/fixed_seed_{sd}")
        agent_ckpt = Path(f"outputs/checkpoints/agent_seed_{sd}")
        if not fixed_ckpt.exists() or not agent_ckpt.exists():
            raise FileNotFoundError(f"Missing checkpoint for seed {sd}: check {fixed_ckpt} and {agent_ckpt}")

        print(f"[Grader] Evaluating Group A Fixed Recipe (seed={sd})...")
        f_id, _ = run_blind_eval(str(fixed_ckpt), hidden_test)
        f_ood, _ = run_blind_eval(str(fixed_ckpt), ood_test)
        fixed_id_runs.append(f_id)
        fixed_ood_runs.append(f_ood)

        print(f"[Grader] Evaluating Group B Gemini-4-Neon Agent (seed={sd})...")
        a_id, _ = run_blind_eval(str(agent_ckpt), hidden_test)
        a_ood, _ = run_blind_eval(str(agent_ckpt), ood_test)
        agent_id_runs.append(a_id)
        agent_ood_runs.append(a_ood)

    ledger = update_budget_ledger(
        ledger_path,
        gpu_seconds_delta=time.time() - t0,
        event_note=f"Blind Holdout & OOD Grading across seeds={seeds}",
    )

    # Inference unit cost comparison per 1,000 contract queries (avg ~850 input + 60 output tokens)
    avg_in_per_1k = 850_000
    avg_out_per_1k = 60_000
    frontier_1k_usd = (avg_in_per_1k / 1e6) * GEMINI_4_NEON_INPUT_PER_1M + (avg_out_per_1k / 1e6) * GEMINI_4_NEON_OUTPUT_PER_1M
    small_15b_1k_usd = ((avg_in_per_1k + avg_out_per_1k) / 1e6) * SMALL_MODEL_INFER_PER_1M_TOK
    cost_ratio_pct = round(100.0 * small_15b_1k_usd / frontier_1k_usd, 2)

    fixed_id_sum = summarize_across_seeds(fixed_id_runs)
    fixed_ood_sum = summarize_across_seeds(fixed_ood_runs)
    agent_id_sum = summarize_across_seeds(agent_id_runs)
    agent_ood_sum = summarize_across_seeds(agent_ood_runs)

    summary = {
        "seeds_evaluated": seeds,
        "training_step_budget_per_seed": 300,
        "groups": {
            "group_0_untrained_base": {
                "in_domain": base_id,
                "ood_generalization": base_ood,
                "trials_per_seed": 0,
            },
            "group_a_human_fixed": {
                "in_domain_summary": fixed_id_sum,
                "ood_summary": fixed_ood_sum,
                "per_seed_in_domain": fixed_id_runs,
                "trials_per_seed": 1,
            },
            "group_b_gemini4_agent": {
                "in_domain_summary": agent_id_sum,
                "ood_summary": agent_ood_sum,
                "per_seed_in_domain": agent_id_runs,
                "trials_per_seed": 3,
            },
        },
        "economics": {
            "total_experiment_cost_usd": round(ledger["total_spent_usd"], 2),
            "gemini4_api_cost_usd": round(ledger["api_spent_usd"], 2),
            "colab_gpu_est_cost_usd": round(ledger["gpu_Compute_est_usd"], 2),
            "infer_1k_queries_frontier_usd": round(frontier_1k_usd, 4),
            "infer_1k_queries_finetuned_1_5b_usd": round(small_15b_1k_usd, 4),
            "small_vs_frontier_infer_cost_pct": cost_ratio_pct,
        },
        "script_placeholders": {
            "{{EXP_BASE_ACC}}": f"{base_id['token_f1']:.1f}%",
            "{{EXP_FIXED_ACC}}": f"{fixed_id_sum['token_f1_mean']:.1f}%",
            "{{EXP_AGENT_ACC}}": f"{agent_id_sum['token_f1_mean']:.1f}%",
            "{{EXP_AGENT_OOD_ACC}}": f"{agent_ood_sum['token_f1_mean']:.1f}%",
            "{{EXP_TOTAL_COST_USD}}": f"{ledger['total_spent_usd']:.2f}",
        },
    }

    out_path = Path("outputs/results_summary.json")
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n================ FINAL BLIND BENCHMARK SUMMARY ================")
    print(json.dumps(summary["script_placeholders"], indent=2, ensure_ascii=False))
    print(f"Saved full report to {out_path}")


if __name__ == "__main__":
    main()

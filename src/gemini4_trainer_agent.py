#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 3 (Group B): Gemini-4-Neon Autonomous Fine-Tuning Agent.
Strictly obeys the same 300-step total training budget as Group A, splitting it across
3 iterative diagnostic pilots (80 + 100 + 120 steps) on an internal train/val split
carved ONLY from `data/agent_workspace/train_pool.jsonl`.

Reuses `GEMINI_API_KEY` (shared with Nano Banana 3) via `google-genai` SDK with
`thinking_level="high"` and enforces a $5.00 API sub-budget circuit breaker.
"""

import argparse
import gc
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from google import genai
from google.genai import types
from unsloth import FastLanguageModel, is_bfloat16_supported
from trl import SFTConfig, SFTTrainer

from common_utils import (
    BASE_MODEL_ID,
    GEMINI_4_NEON_INPUT_PER_1M,
    GEMINI_4_NEON_OUTPUT_PER_1M,
    aggregate_metrics,
    build_sft_config,
    compute_sample_metrics,
    format_chat_example,
    load_jsonl,
    update_budget_ledger,
)

AGENT_MODEL_ID = "gemini-4-neon"
API_SUB_BUDGET_CAP_USD = 5.00

VALID_MODULES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}

AGENT_SYSTEM_PROMPT = """You are an expert autonomous ML fine-tuning agent evaluated under a strict TinkerBench protocol.
You are fine-tuning `Qwen2.5-1.5B-Instruct` (4-bit QLoRA) on a legal contract verbatim clause extraction task (`contract-clauses`).
If a contract excerpt lacks the requested clause, the target output is `NONE`; otherwise it must be the exact verbatim span.

You have a STRICT total training step budget across 3 sequential pilot runs (from scratch each pilot, selecting the best validation checkpoint).
Analyze:
1. Training split class imbalance (`none_ratio` vs positive spans).
2. Prior pilot validation metrics (`token_f1`, `exact_match`, `none_fp_rate`, `lazy_none_fn_rate`).
   - High `lazy_none_fn_rate` means the model is over-predicting `NONE` due to majority-class imbalance! Fix by lowering `none_keep_ratio` (e.g., 0.35 - 0.55) or repeating positive examples (`pos_upsample_factor` 1 or 2).
   - High `none_fp_rate` means the model hallucinates quotes when answer is `NONE`! Increase `none_keep_ratio`.
3. Sampled validation failure cases.

Respond with ONLY valid JSON matching this schema:
{
  "hypothesis": "Concise 1-2 sentence engineering diagnosis of current bottleneck and exact fix",
  "lora_r": 8 or 16 or 32,
  "lora_alpha": 16 or 32 or 64,
  "learning_rate": float between 5e-5 and 4e-4,
  "target_modules": subset list of ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
  "none_keep_ratio": float between 0.25 and 1.0,
  "pos_upsample_factor": 1 or 2,
  "max_seq_length": 1536 or 2048
}"""


def sanitize_agent_config(raw_cfg: dict[str, Any]) -> dict[str, Any]:
    r = int(raw_cfg.get("lora_r", 16))
    if r not in (8, 16, 32):
        r = 16
    alpha = int(raw_cfg.get("lora_alpha", r * 2))
    if alpha not in (16, 32, 64):
        alpha = r * 2
    lr = float(raw_cfg.get("learning_rate", 1.8e-4))
    lr = max(4e-5, min(4.5e-4, lr))

    mods = [m for m in raw_cfg.get("target_modules", []) if m in VALID_MODULES]
    if not mods:
        mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    none_keep = float(raw_cfg.get("none_keep_ratio", 0.5))
    none_keep = max(0.25, min(1.0, none_keep))

    pos_up = int(raw_cfg.get("pos_upsample_factor", 1))
    pos_up = 2 if pos_up >= 2 else 1

    seq_len = 2048 if int(raw_cfg.get("max_seq_length", 1536)) >= 2048 else 1536

    return {
        "hypothesis": str(raw_cfg.get("hypothesis", "Rebalance NONE ratio and expand LoRA modules.")),
        "lora_r": r,
        "lora_alpha": alpha,
        "learning_rate": lr,
        "target_modules": mods,
        "none_keep_ratio": round(none_keep, 3),
        "pos_upsample_factor": pos_up,
        "max_seq_length": seq_len,
    }


def query_gemini4_agent(client: genai.Client, state_payload: dict[str, Any], ledger_path: Path) -> dict[str, Any]:
    if ledger_path.exists():
        cur_ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        if cur_ledger.get("api_spent_usd", 0.0) >= API_SUB_BUDGET_CAP_USD:
            raise RuntimeError(f"Gemini API sub-budget cap (${API_SUB_BUDGET_CAP_USD}) reached!")

    resp = client.models.generate_content(
        model=AGENT_MODEL_ID,
        contents=json.dumps(state_payload, ensure_ascii=False, indent=2),
        config=types.GenerateContentConfig(
            system_instruction=AGENT_SYSTEM_PROMPT,
            response_mime_type="application/json",
            thinking_config=types.ThinkingConfig(thinking_level="high"),
            temperature=0.2,
        ),
    )

    usage = resp.usage_metadata
    in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
    think_tok = int(getattr(usage, "thoughts_token_count", 0) or 0)
    billed_out_tok = out_tok + think_tok

    api_cost = (in_tok / 1e6) * GEMINI_4_NEON_INPUT_PER_1M + (billed_out_tok / 1e6) * GEMINI_4_NEON_OUTPUT_PER_1M
    update_budget_ledger(
        ledger_path,
        api_cost_delta=api_cost,
        input_tokens_delta=in_tok,
        output_tokens_delta=billed_out_tok,
        event_note=f"Gemini-4-Neon decision call (in={in_tok}, out+think={billed_out_tok}, ${api_cost:.4f})",
    )

    parsed = json.loads(resp.text)
    return sanitize_agent_config(parsed)


@torch.inference_mode()
def evaluate_on_agent_val(model: Any, tokenizer: Any, val_rows: list[dict[str, Any]]) -> tuple[dict[str, float], list[dict[str, str]]]:
    FastLanguageModel.for_inference(model)
    per_sample = []
    failures = []

    for row in val_rows:
        prompt = format_chat_example(tokenizer, row["context"], row["question"], answer=None)
        inputs = tokenizer([prompt], return_tensors="pt").to(model.device)
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        pred = tokenizer.decode(gen_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        m = compute_sample_metrics(pred, row["answer"])
        per_sample.append(m)

        if m["token_f1"] < 0.5 and len(failures) < 8:
            failures.append({
                "question": row["question"][:140],
                "ground_truth": row["answer"][:180],
                "model_prediction": pred[:180],
            })

    return aggregate_metrics(per_sample), failures


def curate_pilot_dataset(train_sub: list[dict[str, Any]], cfg: dict[str, Any], tokenizer: Any, seed: int) -> Dataset:
    rng = random.Random(seed)
    positives = [r for r in train_sub if not r["is_none"]]
    negatives = [r for r in train_sub if r["is_none"]]
    rng.shuffle(negatives)

    keep_n = max(16, int(len(negatives) * cfg["none_keep_ratio"]))
    curated = (positives * cfg["pos_upsample_factor"]) + negatives[:keep_n]
    rng.shuffle(curated)

    formatted = [
        {"text": format_chat_example(tokenizer, r["context"], r["question"], r["answer"])}
        for r in curated
    ]
    return Dataset.from_list(formatted)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total-step-budget", type=int, default=300)
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY environment variable is required.")

    client = genai.Client(api_key=api_key)
    ledger_path = Path("outputs/budget_ledger.json")
    trial_log_path = Path("outputs/trial_logs.jsonl")
    trial_log_path.parent.mkdir(parents=True, exist_ok=True)

    # STRICT ISOLATION: Agent only touches `data/agent_workspace/train_pool.jsonl`
    pool = load_jsonl(Path("data/agent_workspace/train_pool.jsonl"))
    rng = random.Random(args.seed)
    pool_copy = list(pool)
    rng.shuffle(pool_copy)

    # Agent carves 64 balanced-stratified examples for internal validation, 336 for training
    pos_all = [x for x in pool_copy if not x["is_none"]]
    neg_all = [x for x in pool_copy if x["is_none"]]
    agent_val = pos_all[:32] + neg_all[:32]
    agent_train = pos_all[32:] + neg_all[32:]
    rng.shuffle(agent_val)
    rng.shuffle(agent_train)

    # Split 300 total gradient steps into 3 diagnostic pilots: 80 + 100 + 120 = 300
    b = args.total_step_budget
    pilot_steps_schedule = [int(b * 0.27), int(b * 0.33), b - int(b * 0.27) - int(b * 0.33)]

    history: list[dict[str, Any]] = []
    best_val_f1 = -1.0
    best_ckpt_dir = Path(f"outputs/checkpoints/agent_seed_{args.seed}")
    tmp_pilot_root = Path(f"outputs/checkpoints/_pilots_seed_{args.seed}")

    dataset_stats = {
        "agent_train_total": len(agent_train),
        "agent_train_positive_clauses": sum(1 for x in agent_train if not x["is_none"]),
        "agent_train_none_clauses": sum(1 for x in agent_train if x["is_none"]),
        "agent_train_none_ratio": round(sum(1 for x in agent_train if x["is_none"]) / len(agent_train), 3),
        "agent_val_size": len(agent_val),
    }

    for round_idx, step_alloc in enumerate(pilot_steps_schedule, start=1):
        state_report = {
            "seed": args.seed,
            "pilot_round": f"{round_idx}/{len(pilot_steps_schedule)}",
            "steps_allocated_this_pilot": step_alloc,
            "remaining_steps_after_this_pilot": sum(pilot_steps_schedule[round_idx:]),
            "dataset_statistics": dataset_stats,
            "previous_pilots": history,
        }

        print(f"\n[Agent Seed={args.seed} | Round {round_idx}/3] Querying {AGENT_MODEL_ID} (steps={step_alloc})...")
        cfg = query_gemini4_agent(client, state_report, ledger_path)
        print(f"[Agent Hypothesis] {cfg['hypothesis']}")
        print(f"[Agent Config] {json.dumps({k: v for k, v in cfg.items() if k != 'hypothesis'})}")

        t0 = time.time()
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=BASE_MODEL_ID,
            max_seq_length=cfg["max_seq_length"],
            dtype=None,
            load_in_4bit=True,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=cfg["lora_r"],
            target_modules=cfg["target_modules"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=0.0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=args.seed + round_idx,
        )

        curated_ds = curate_pilot_dataset(agent_train, cfg, tokenizer, seed=args.seed + round_idx)
        pilot_dir = tmp_pilot_root / f"round_{round_idx}"
        sft_cfg = build_sft_config(
            SFTConfig,
            output_dir=str(pilot_dir / "_tmp"),
            max_steps=step_alloc,
            lr=cfg["learning_rate"],
            max_seq_length=cfg["max_seq_length"],
            seed=args.seed + round_idx,
            bf16_supported=is_bfloat16_supported(),
        )

        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=curated_ds,
            args=sft_cfg,
        )
        tr_out = trainer.train()
        val_metrics, sample_failures = evaluate_on_agent_val(model, tokenizer, agent_val)
        gpu_elapsed = time.time() - t0

        update_budget_ledger(
            ledger_path,
            gpu_seconds_delta=gpu_elapsed,
            event_note=f"Group B Pilot {round_idx} (seed={args.seed}, steps={step_alloc}, val_f1={val_metrics['token_f1']}%)",
        )

        is_new_best = val_metrics["token_f1"] > best_val_f1
        if is_new_best:
            best_val_f1 = val_metrics["token_f1"]
            if best_ckpt_dir.exists():
                shutil.rmtree(best_ckpt_dir)
            best_ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(best_ckpt_dir))
            tokenizer.save_pretrained(str(best_ckpt_dir))

        log_entry = {
            "seed": args.seed,
            "round": round_idx,
            "steps": step_alloc,
            "train_loss": round(float(tr_out.training_loss), 4),
            "curated_train_size": len(curated_ds),
            "config": cfg,
            "val_metrics": val_metrics,
            "selected_as_best_checkpoint": is_new_best,
            "gpu_seconds": round(gpu_elapsed, 1),
            "sample_failures": sample_failures,
        }
        history.append({k: v for k, v in log_entry.items() if k != "sample_failures"} | {"sample_failures": sample_failures[:4]})
        with trial_log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

        print(
            f"[Pilot {round_idx} Result] Val Token-F1={val_metrics['token_f1']}% | "
            f"Lazy-NONE-FN={val_metrics['lazy_none_fn_rate']}% | Best={is_new_best}"
        )

        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()

    if tmp_pilot_root.exists():
        shutil.rmtree(tmp_pilot_root)
    print(f"[Group B Complete] Seed={args.seed} best checkpoint (Val F1={best_val_f1}%) saved to {best_ckpt_dir}")


if __name__ == "__main__":
    main()

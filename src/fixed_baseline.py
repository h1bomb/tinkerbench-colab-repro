#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 2 (Group A): Human Textbook Fixed Fine-Tuning Recipe.
Trains Qwen2.5-1.5B-Instruct (4-bit QLoRA) for 300 steps in a single shot
using standard textbook parameters:
  - r=16, lora_alpha=32, lr=2e-4, target_modules=["q_proj", "v_proj"]
  - Raw imbalanced train_pool fed directly without validation diagnostic or class rebalancing.
"""

import argparse
import gc
import time
from pathlib import Path

import torch
from datasets import Dataset
from unsloth import FastLanguageModel, is_bfloat16_supported
from trl import SFTConfig, SFTTrainer

from common_utils import (
    BASE_MODEL_ID,
    build_sft_config,
    format_chat_example,
    load_jsonl,
    update_budget_ledger,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=300)
    args = parser.parse_args()

    t0 = time.time()
    train_rows = load_jsonl(Path("data/agent_workspace/train_pool.jsonl"))

    max_seq_length = 1536
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL_ID,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    # Standard textbook attention-only LoRA setup
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "v_proj"],
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    formatted = [
        {"text": format_chat_example(tokenizer, r["context"], r["question"], r["answer"])}
        for r in train_rows
    ]
    hf_train = Dataset.from_list(formatted).shuffle(seed=args.seed)

    out_dir = Path(f"outputs/checkpoints/fixed_seed_{args.seed}")
    sft_cfg = build_sft_config(
        SFTConfig,
        output_dir=str(out_dir / "_trainer_tmp"),
        max_steps=args.max_steps,
        lr=2e-4,
        max_seq_length=max_seq_length,
        seed=args.seed,
        bf16_supported=is_bfloat16_supported(),
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=hf_train,
        args=sft_cfg,
    )
    train_result = trainer.train()

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    elapsed = time.time() - t0
    update_budget_ledger(
        Path("outputs/budget_ledger.json"),
        gpu_seconds_delta=elapsed,
        event_note=f"Group A Fixed Baseline (seed={args.seed}, steps={args.max_steps}, loss={train_result.training_loss:.4f})",
    )
    print(f"[Group A Done] Seed={args.seed} saved to {out_dir} in {elapsed:.1f}s")

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

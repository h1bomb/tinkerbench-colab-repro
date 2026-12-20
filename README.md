# TinkerBench Colab Reproduction (`contract-clauses` · Budget < $20)

Autonomous Agentic Fine-Tuning vs. Human Fixed Hyperparameters on **Google Colab** (Single T4/L4 GPU), reproducing the core evaluation protocol of **Thinking Machines Lab's TinkerBench** (`thinkymachines/contract-clauses`).

## Key Highlights
- **Strict Holdout Isolation**: Agent workspace (`data/agent_workspace/`) is physically separated from the blind grader vault (`data/holdout_vault/`).
- **Fair Compute Budget**: Both Human Fixed Recipe (Group A) and Gemini-4-Neon Agentic Loop (Group B) are locked to **300 total gradient update steps** per seed on `unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit`.
- **Shared API Key**: Reuses `GEMINI_API_KEY` (shared with Nano Banana 3) to invoke `gemini-4-neon` with `thinking_level="high"`, protected by a hard $5.00 API circuit breaker (total Colab + API spend typically < $3.50).

## Quickstart (Google Colab)
```bash
export GEMINI_API_KEY="your_ai_studio_key_here"
bash run_all_colab.sh --seeds 42,1024,2026
```

## Outputs Generated for Video Production
- `outputs/trial_logs.jsonl` — Full Gemini 4 Neon reasoning hypotheses, hyperparameter diffs, validation F1 trajectory, and token spend.
- `outputs/budget_ledger.json` — Real-time API + GPU cost accounting.
- `outputs/results_summary.json` — Mean ± Std metrics across seeds + `script_placeholders` ready to backfill `{{EXP_*}}` slots in Qwen TTS voiceover scripts.
- `outputs/figures/fig1_accuracy_comparison.png` & `outputs/figures/fig2_pareto_frontier.png` — 1920x1080 dark-mode charts ready for OpenMotion.

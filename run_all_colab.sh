#!/usr/bin/env bash
set -euo pipefail

SEEDS="42,1024,2026"
while [[ $# -gt 0 ]]; do
  case $1 in
    --seeds) SEEDS="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

if [[ -z "${GEMINI_API_KEY:-}" ]]; then
  echo "[ERROR] GEMINI_API_KEY is not set. Export your NanoBanana3 / Google AI Studio key first."
  exit 1
fi

echo "============================================================"
echo "[Step 0/5] Installing Colab Dependencies (Unsloth + GenAI SDK)"
echo "============================================================"
pip install -q --upgrade pip
pip install -q "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git" || pip install -q unsloth
pip install -q -r requirements.txt

echo "============================================================"
echo "[Step 1/5] Preparing Isolated CUAD Contract-Clauses Dataset"
echo "============================================================"
python3 src/prepare_cuad_task.py

IFS=',' read -ra SEED_ARR <<< "$SEEDS"
for SEED in "${SEED_ARR[@]}"; do
  echo "============================================================"
  echo "[Step 2/5] Running Group A: Human Fixed Recipe (Seed=${SEED})"
  echo "============================================================"
  python3 src/fixed_baseline.py --seed "${SEED}" --max-steps 300

  echo "============================================================"
  echo "[Step 3/5] Running Group B: Gemini-4-Neon Agent Loop (Seed=${SEED})"
  echo "============================================================"
  python3 src/gemini4_trainer_agent.py --seed "${SEED}" --total-step-budget 300
done

echo "============================================================"
echo "[Step 4/5] Running Blind Holdout & OOD Generalization Grader"
echo "============================================================"
python3 src/hidden_grader.py --seeds "${SEEDS}"

echo "============================================================"
echo "[Step 5/5] Rendering 1080p Dark-Mode Benchmark Charts"
echo "============================================================"
python3 src/plot_results.py

echo "[DONE] All artifacts ready in ./outputs/"

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reads `outputs/results_summary.json` and replaces `{{EXP_*}}` placeholders
in any target markdown/json voiceover script before sending to Colab Qwen TTS.
"""

import json
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python3 src/fill_script_placeholders.py <input_script> <output_script>")
        sys.exit(1)

    summary = json.loads(Path("outputs/results_summary.json").read_text(encoding="utf-8"))
    slots: dict[str, str] = summary["script_placeholders"]

    content = Path(sys.argv[1]).read_text(encoding="utf-8")
    for k, v in slots.items():
        content = content.replace(k, str(v))

    Path(sys.argv[2]).write_text(content, encoding="utf-8")
    print(f"[Backfill Complete] Replaced {len(slots)} slots -> {sys.argv[2]}")


if __name__ == "__main__":
    main()

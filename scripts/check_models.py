#!/usr/bin/env python3
"""Smoke-test the real plug-ins without running the whole split.

Examples::

    cd tanlm
    # Load ZipFormer and transcribe one sample.
    python scripts/check_models.py --config configs/experiment_real.yaml

    # Also load Qwen and generate a short response (slow on CPU).
    python scripts/check_models.py --config configs/experiment_real.yaml --llm

    # Use a specific audio file and a smaller generation budget.
    python scripts/check_models.py --audio Dataset/public_test/audio/public_0003/public_0003.wav \
        --llm --max-new-tokens 64
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Sequence

sys.dont_write_bytecode = True

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import AppConfig, load_config  # noqa: E402
from src.factory import build_agent, build_asr  # noqa: E402
from src.utils.paths import (  # noqa: E402
    CHECKPOINTS_DIR,
    configure_hf_environment,
    resolve_project_path,
)

DEFAULT_AUDIO = PROJECT_ROOT / "Dataset/public_test/audio/public_0002/public_0002.wav"


def _resolve_config(path: Path) -> Path:
    if path.is_absolute() or path.is_file():
        return path
    candidate = PROJECT_ROOT / path
    return candidate if candidate.is_file() else path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load and smoke-test real models")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "experiment_real.yaml",
    )
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO)
    parser.add_argument("--skip-asr", action="store_true", help="Do not load ASR")
    parser.add_argument("--llm", action="store_true", help="Also load Qwen and generate")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--hf-home", type=Path, default=None)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Fail instead of downloading a missing checkpoint",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config: AppConfig = load_config(_resolve_config(args.config))
    if args.hf_home is not None:
        config = replace(
            config,
            runtime=replace(config.runtime, hf_home=str(args.hf_home)),
        )
    if args.local_files_only:
        config = replace(
            config,
            asr=replace(config.asr, local_files_only=True),
            llm=replace(config.llm, local_files_only=True),
        )

    hf_home = configure_hf_environment(config.runtime.hf_home, force=True)
    print(f"HF_HOME={hf_home}")
    print(f"CHECKPOINTS_DIR={CHECKPOINTS_DIR}")

    if not args.skip_asr:
        asr = build_asr(config)
        audio = resolve_project_path(args.audio)
        if not audio.is_file():
            raise SystemExit(f"Audio file not found: {audio}")
        print(f"\n[ASR] {type(asr).__name__}: loading ...")
        started = time.time()
        asr.load()
        print(f"[ASR] loaded in {time.time() - started:.1f}s")
        started = time.time()
        transcript = asr.transcribe(str(audio))
        print(f"[ASR] {audio.name}: {transcript!r}")
        print(f"[ASR] transcribed in {time.time() - started:.1f}s")

    if args.llm:
        agent = build_agent(config)
        # Keep the smoke test short even when the YAML budget is large.
        if hasattr(agent, "max_new_tokens"):
            agent.max_new_tokens = args.max_new_tokens
        print(f"\n[LLM] {type(agent).__name__}: loading ...")
        started = time.time()
        agent.load()
        print(f"[LLM] loaded in {time.time() - started:.1f}s")
        started = time.time()
        answer = agent.generate(
            [
                {
                    "role": "user",
                    "content": 'Chỉ trả về một JSON object: {"final": "ok"}',
                }
            ]
        )
        print(f"[LLM] response: {answer!r}")
        print(f"[LLM] generated in {time.time() - started:.1f}s")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

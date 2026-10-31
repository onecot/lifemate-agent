#!/usr/bin/env python3
"""LoRA SFT of Qwen3.5-4B for LifeMate, in the native-tool ReAct format.

The training conversation is exactly the one the inference agent must build:

    system rules + sample context + installed apps
    + earlier user turns / assistant tool calls / tool results
    + final user request
    + one assistant tool-call turn per gold call, each followed by its gold
      tool result
    + a short final assistant reply ("Xong.")

Loss is computed **only on assistant tokens**; tool results, user text and the
system prompt are masked with -100.  This is the format that produced the team's
57.94 public score.

Run with the shared Qwen3.5 environment (transformers 5.20 + peft 0.21):

    cd /path/to/ZaloAI/tanlm
    PYTHONPATH=../env/qwen35-py310-tfm5.20:../env/venv-se-py310-torch2.6/lib/python3.10/site-packages \
      ../env/conda-zac-py310-torch2.6-tfm5.20/bin/python train/sft_qwen35.py \
        --model ../env/hf_cache/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
        --output-dir checkpoints/llm/qwen3.5_sft_v1

The 219 held-out samples (apps exchange_rate / flights / gold_price / lottery)
are excluded from training by default.  ``--include-dev`` trains on all 1,545
samples instead.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

# Keep Hugging Face writes inside tanlm/.
_TANLM = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(_TANLM / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_CACHE", str(Path(os.environ["HF_HOME"]) / "hub"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(_TANLM))
from qwen35_format import (  # noqa: E402
    DEV_APPS,
    dev_ids,
    encode,
    load_jsonl,
)
from src.utils.progress import (  # noqa: E402
    ProgressReporter,
    disable_transformers_progress,
    format_duration,
    get_logger,
    gpu_status,
    log_block,
    log_summary,
    quiet_hf_progress,
)


# ---------------------------------------------------------------------------
# Defaults / paths
# ---------------------------------------------------------------------------
def default_model_path() -> str:
    """Prefer a local checkpoint; never require the network."""

    env = os.environ.get("TANLM_QWEN35_MODEL")
    if env and Path(env).exists():
        return env
    local = _TANLM / "checkpoints" / "llm" / "Qwen3.5-4B"
    if (local / "config.json").is_file():
        return str(local)
    shared = _TANLM.parent / "env" / "hf_cache" / "hub"
    matches = sorted(shared.glob("models--Qwen--Qwen3.5-4B/snapshots/*/config.json"))
    if matches:
        return str(matches[-1].parent)
    return "Qwen/Qwen3.5-4B"


def default_data_dir() -> Path:
    return _TANLM / "Dataset"


def make_readable(path: Path) -> None:
    """Let teammates and vLLM read the checkpoint (NFS-safe, no secrets)."""

    for item in [path, *path.rglob("*")]:
        try:
            item.chmod(0o755 if item.is_dir() else 0o644)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Collator: pad and keep only the logits needed by the assistant targets
# ---------------------------------------------------------------------------
class AssistantOnlyCollator:
    """Pad a batch and return ``logits_to_keep`` positions.

    ``labels`` already contain -100 on prompt/tool tokens.  ``logits_to_keep``
    contains every position t whose next token is supervised (label[t+1] !=
    -100).  The model then runs its 248K-vocab lm_head only on those positions,
    which is what keeps a 16K-token sample inside 24 GB.
    """

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        if len(features) != 1:
            raise ValueError(
                "AssistantOnlyCollator currently supports batch_size=1; "
                "the 16K context + 248K vocab need per-sample logits positions."
            )
        feature = features[0]
        input_ids = torch.tensor([feature["input_ids"]], dtype=torch.long)
        labels = torch.tensor([feature["labels"]], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        positions = [
            index
            for index in range(labels.shape[1] - 1)
            if int(labels[0, index + 1]) != -100
        ]
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "logits_to_keep": torch.tensor(positions, dtype=torch.long),
        }


class EncodedDataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_model(
    model_path: str,
    device: str,
    load_in_4bit: bool,
    bf16: bool,
    rank: int,
    lora_alpha: int,
    lora_dropout: float,
):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    dtype = torch.bfloat16 if bf16 else torch.float16
    kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "attn_implementation": "sdpa",
    }
    if device.startswith("cuda"):
        kwargs["device_map"] = {"": int(device.split(":")[-1]) if ":" in device else 0}
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["dtype"] = dtype
    else:
        kwargs["dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    model.config.use_cache = False
    if load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()

    lora = LoraConfig(
        r=rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
        bias="none",
    )
    model = get_peft_model(model, lora)
    model.train()
    return model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=default_model_path(), help="local Qwen3.5-4B path")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--output-dir", type=Path, default=_TANLM / "checkpoints" / "llm" / "qwen3.5_sft_v1")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-seq-length", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="QLoRA fallback for a 24 GB GPU; compute stays bf16.",
    )
    parser.add_argument("--include-dev", action="store_true", help="train on all 1,545 samples")
    parser.add_argument("--limit", type=int, default=0, help="first N train samples (smoke test)")
    parser.add_argument("--max-steps", type=int, default=0, help="stop after N optimizer steps")
    parser.add_argument("--resume", type=int, default=0, help="load epoch<N> and continue")
    parser.add_argument("--dry-run", action="store_true", help="build/tokenise data only")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train.log"

    logger = get_logger("sft_qwen35", log_file=str(log_path))

    def say(message: str) -> None:
        logger.info(message)

    log_block(
        logger,
        f"LifeMate SFT Qwen3.5-4B | {time.strftime('%Y-%m-%d %H:%M:%S')}",
        [
            ("model", args.model),
            ("data", args.data_dir),
            ("output", out),
            ("log", log_path),
            (
                "lora",
                f"r={args.rank} alpha={args.lora_alpha} "
                f"dropout={args.lora_dropout} all-linear",
            ),
            ("precision", f"bf16={args.bf16} 4bit={args.load_in_4bit}"),
            (
                "optim",
                f"epochs={args.epochs} lr={args.lr} batch={args.batch_size} "
                f"accum={args.grad_accum} max_len={args.max_seq_length}",
            ),
            ("device", gpu_status(args.device)),
        ],
    )

    train_path = args.data_dir / "train" / "train.jsonl"
    catalog_path = args.data_dir / "train" / "train_tools_catalog.json"
    if not train_path.is_file():
        raise FileNotFoundError(f"train.jsonl not found: {train_path}")
    if not catalog_path.is_file():
        raise FileNotFoundError(f"catalog not found: {catalog_path}")

    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    items = load_jsonl(train_path)
    dev = dev_ids(items)
    train_items = items if args.include_dev else [item for item in items if item["id"] not in dev]
    if args.limit:
        train_items = train_items[: args.limit]

    say(f"samples   : total={len(items)} dev={len(dev)} train={len(train_items)}")
    say(f"dev apps  : {', '.join(sorted(DEV_APPS))}")
    dev_items = [item for item in items if item["id"] in dev]
    (out / "dev_ids.json").write_text(
        json.dumps(sorted(dev), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "train_ids.json").write_text(
        json.dumps([str(item["id"]) for item in train_items], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "dev.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in dev_items),
        encoding="utf-8",
    )

    # Tokenizer first: encoding is independent of the model weights.
    quiet_hf_progress()
    say("loading   : tokenizer (first run imports transformers)")
    from transformers import AutoTokenizer

    disable_transformers_progress()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.save_pretrained(out)

    rows: list[dict[str, Any]] = []
    skipped = 0
    started = time.perf_counter()
    tokenize = ProgressReporter(
        train_items,
        total=len(train_items),
        desc="tokenize",
        logger=logger,
        log_every=100,
        unit="sample",
    )
    for item in tokenize:
        try:
            encoded = encode(
                tokenizer,
                item,
                catalog,
                max_seq_length=args.max_seq_length,
            )
        except Exception as exc:  # keep one bad sample from killing a 4-hour run
            skipped += 1
            logger.warning("SKIP %s: %s: %s", item.get("id"), type(exc).__name__, exc)
            tokenize.set_postfix_str(f"kept={len(rows)} skipped={skipped}")
            continue
        if encoded is None:
            skipped += 1
            tokenize.set_postfix_str(f"kept={len(rows)} skipped={skipped}")
            continue
        rows.append(encoded)
        tokenize.set_postfix_str(f"kept={len(rows)} skipped={skipped}")

    if not rows:
        raise RuntimeError("no usable training rows after tokenisation")

    total_tokens = sum(row["n_tokens"] for row in rows)
    total_target = sum(row["n_target"] for row in rows)
    say(
        f"encoded   : kept={len(rows)} skipped={skipped} in {time.perf_counter() - started:.1f}s | "
        f"{total_tokens / 1e6:.1f}M tokens | {total_target:,} target tokens/epoch"
    )
    lengths = sorted(row["n_tokens"] for row in rows)
    say(
        f"length    : median={lengths[len(lengths) // 2]} p95={lengths[int(0.95 * len(lengths))]} "
        f"max={lengths[-1]}"
    )

    report = {
        "model": args.model,
        "data": str(train_path),
        "n_total": len(items),
        "n_dev": len(dev),
        "n_train": len(train_items),
        "n_encoded": len(rows),
        "n_skipped": skipped,
        "tokens": total_tokens,
        "target_tokens_per_epoch": total_target,
        "max_seq_length": args.max_seq_length,
        "lora": {
            "r": args.rank,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_modules": "all-linear",
        },
        "optim": {
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "bf16": args.bf16,
            "load_in_4bit": args.load_in_4bit,
        },
        "dev_apps": sorted(DEV_APPS),
    }
    (out / "data_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if args.dry_run:
        say("dry-run   : data built successfully; model not loaded")
        return 0
    if args.batch_size != 1:
        raise ValueError("--batch-size must be 1 for the 16K / 248K-vocab collator")

    say("loading   : Qwen3.5-4B (this can take 1-3 minutes)")
    try:
        model = load_model(
            args.model,
            args.device,
            args.load_in_4bit,
            args.bf16,
            args.rank,
            args.lora_alpha,
            args.lora_dropout,
        )
    except torch.cuda.OutOfMemoryError:
        say(
            "OOM while loading. Retry with --load-in-4bit (QLoRA) or free GPU 0; "
            "the 24 GB card needs the 4-bit path when other jobs are resident."
        )
        raise

    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    say(f"model     : {type(model).__name__} | trainable {trainable / 1e6:.1f}M")

    if args.resume:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        source = out / f"epoch{args.resume}"
        if not (source / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"resume adapter not found: {source}")
        result = set_peft_model_state_dict(
            model, load_file(source / "adapter_model.safetensors")
        )
        if result.unexpected_keys:
            raise RuntimeError(f"unexpected adapter keys: {result.unexpected_keys[:5]}")
        say(f"resume    : weights from {source}")

    dataset = EncodedDataset(rows)
    collator = AssistantOnlyCollator(tokenizer.pad_token_id)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0)

    steps_per_epoch = math.ceil(len(dataset) / args.grad_accum)
    total_steps = args.epochs * steps_per_epoch
    done_steps = args.resume * steps_per_epoch
    warmup = max(1, total_steps // 20)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(
            (step + done_steps + 1) / warmup,
            0.5 * (1 + math.cos(math.pi * min(1.0, (step + done_steps) / total_steps))),
        ),
    )
    say(f"schedule  : {steps_per_epoch} steps/epoch | {total_steps} total | warmup {warmup}")

    order_rng = random.Random(args.seed)
    step = done_steps
    started = time.perf_counter()
    smooth_loss = 0.0
    tokens_seen = 0
    peak_vram = 0.0
    epoch_means: list[float] = []
    stop = False
    last_epoch = args.resume - 1

    for epoch in range(args.resume, args.epochs):
        last_epoch = epoch
        order = list(range(len(dataset)))
        order_rng.shuffle(order)
        epoch_loss = 0.0
        epoch_count = 0
        chunk_starts = list(range(0, len(order), args.grad_accum))

        progress = ProgressReporter(
            chunk_starts,
            total=len(chunk_starts),
            desc=f"epoch {epoch + 1}/{args.epochs}",
            logger=logger,
            log_every=10,
            unit="step",
        )
        try:
            for start in progress:
                chunk = order[start : start + args.grad_accum]
                chunk_loss = 0.0
                chunk_tokens = 0
                for index in chunk:
                    batch = collator([dataset[index]])
                    positions = batch["logits_to_keep"].to(args.device)
                    if positions.numel() == 0:
                        continue
                    labels = batch["labels"].to(args.device)
                    try:
                        logits = model(
                            input_ids=batch["input_ids"].to(args.device),
                            attention_mask=batch["attention_mask"].to(args.device),
                            logits_to_keep=positions,
                        ).logits[0]
                    except torch.cuda.OutOfMemoryError:
                        say(
                            "OOM during forward. Retry with --load-in-4bit, a smaller "
                            "--max-seq-length, or a free GPU."
                        )
                        raise
                    target = labels[0, positions + 1]
                    loss = F.cross_entropy(logits.float(), target)
                    (loss / len(chunk)).backward()
                    chunk_loss += float(loss.detach())
                    chunk_tokens += int(rows[index].get("n_tokens", 0))
                    epoch_count += 1

                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                epoch_loss += chunk_loss
                tokens_seen += chunk_tokens

                current_loss = chunk_loss / max(len(chunk), 1)
                smooth_loss = (
                    current_loss
                    if smooth_loss == 0.0
                    else 0.9 * smooth_loss + 0.1 * current_loss
                )
                vram_gb = (
                    torch.cuda.memory_allocated() / 2**30
                    if torch.cuda.is_available()
                    else 0.0
                )
                if torch.cuda.is_available():
                    peak_vram = max(
                        peak_vram,
                        torch.cuda.max_memory_allocated() / 2**30,
                    )
                elapsed_step = max(time.perf_counter() - started, 1e-9)
                progress.set_postfix_str(
                    f"ep {epoch + 1}/{args.epochs} "
                    f"step {step}/{total_steps} "
                    f"loss {current_loss:.4f} avg {smooth_loss:.4f} "
                    f"lr {scheduler.get_last_lr()[0]:.2e} "
                    f"vram {vram_gb:.1f}GB "
                    f"tok/s {tokens_seen / elapsed_step:.0f}"
                )

                if args.max_steps and step >= args.max_steps:
                    stop = True
                    break
        finally:
            progress.close()

        epoch_mean = epoch_loss / max(epoch_count, 1)
        epoch_means.append(epoch_mean)
        model.save_pretrained(out / f"epoch{epoch + 1}")
        make_readable(out / f"epoch{epoch + 1}")
        say(
            f"saved     : {out / f'epoch{epoch + 1}'} | "
            f"epoch mean loss {epoch_mean:.4f} | "
            f"elapsed {format_duration(time.perf_counter() - started)}"
        )
        if stop:
            break

    # Final adapter at the output root: export_model.py reads this by default.
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    make_readable(out)
    elapsed = time.perf_counter() - started
    report.update(
        {
            "steps": step,
            "elapsed_sec": round(elapsed, 1),
            "final_epoch": min(args.epochs, max(last_epoch + 1, 0)),
            "stopped_early": stop,
            "tokens_seen": tokens_seen,
            "peak_vram_gb": round(peak_vram, 2) if peak_vram else None,
            "final_loss_ema": round(smooth_loss, 6) if smooth_loss else None,
        }
    )
    (out / "train_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    log_summary(
        logger,
        "Training summary",
        [
            ("Epochs run", f"{len(epoch_means)}"),
            ("Steps", f"{step}/{total_steps}"),
            ("Final loss (EMA)", f"{smooth_loss:.4f}" if smooth_loss else "n/a"),
            (
                "Last epoch mean loss",
                f"{epoch_means[-1]:.4f}" if epoch_means else "n/a",
            ),
            ("Total time", format_duration(elapsed)),
            ("Avg step time", f"{elapsed / max(step - done_steps, 1):.2f}s"),
            ("Throughput", f"{tokens_seen / max(elapsed, 1e-9):.0f} tokens/s"),
            (
                "Peak VRAM",
                f"{peak_vram:.1f} GB" if peak_vram else "n/a (cpu)",
            ),
            ("Adapter", out),
        ],
    )
    say(f"done      : adapter saved to {out}")
    say(f"next      : python train/export_model.py --adapter {out} --output {out / 'merged'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

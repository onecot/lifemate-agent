# Qwen3.5-4B LoRA SFT (`train/`)

Standalone fine-tuning and checkpoint export scripts for the LifeMate native tool-calling agent. See [docs/usage.md](../docs/usage.md) for full end-to-end setup and inference instructions.

| File | Purpose |
|---|---|
| `qwen35_format.py` | Shared native-tool ReAct conversation builder and Vietnamese numeric normalization (`num_norm`) |
| `sft_qwen35.py` | Assistant-only loss LoRA SFT on `Qwen3.5-4B` with `logits_to_keep` memory optimization |
| `export_model.py` | Merges LoRA adapter into standalone `safetensors` weights for Transformers and vLLM |
| `launch_sft.sh` | Convenience wrapper for background training runs |

## Key Technical Details

- **Held-Out Split:** `1,326` train / `219` held-out dev samples (`exchange_rate`, `flights`, `gold_price`, `lottery` excluded from train); `9.3M` total tokens, `124,527` assistant target tokens/epoch (median `6,819`, p95 `9,724`, max `11,403` tokens).
- **Assistant-Only Loss:** Masks system, user, and tool-response tokens (`labels=-100`) so gradients apply strictly to tool-call XML and final assistant turns.
- **24 GB VRAM Compatibility:** Uses `logits_to_keep` to evaluate the 248K-vocab `lm_head` only on supervised target indices, combined with `bf16`, gradient checkpointing, `batch_size=1`, `grad_accum=8`, and optional `--load-in-4bit` QLoRA.
- **vLLM MTP2 Serving:** After merging with `export_model.py`, restore `mtp.*` tensors via `scripts/prepare_mtp_checkpoint.py` before launching `configs/exp_v4_vllm.yaml`.

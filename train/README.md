# SFT Qwen3.5-4B cho LifeMate

Thư mục này chứa hai script độc lập, chỉ ghi dữ liệu trong `tanlm/`:

| File | Việc |
|---|---|
| `qwen35_format.py` | Dựng conversation ReAct native-tool đúng format pipeline 57.94; `num_norm` giống ASR |
| `sft_qwen35.py` | Tokenise, mask loss chỉ trên assistant, LoRA SFT, lưu adapter từng epoch |
| `export_model.py` | Merge LoRA vào base, xuất checkpoint đầy đủ cho transformers/vLLM |

## 1. Môi trường

Qwen3.5 cần transformers 5.x; env này đã có sẵn trên máy. Khai báo một lần
(đường dẫn tùy máy):

```bash
TANLM_ROOT=$(pwd)                # chạy từ tanlm/
ENV_ROOT="$TANLM_ROOT/../env"    # nơi chứa các venv dùng chung
```

```bash
cd "$TANLM_ROOT"

export PYTHONPATH=$ENV_ROOT/qwen35-py310-tfm5.20:$ENV_ROOT/venv-se-py310-torch2.6/lib/python3.10/site-packages
PY=$ENV_ROOT/conda-zac-py310-torch2.6-tfm5.20/bin/python
MODEL=$ENV_ROOT/hf_cache/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
```

Không cần tải Hub: `--model` trỏ thẳng snapshot local và tokenizer dùng `local_files_only=True`.

## 2. Kiểm tra dữ liệu (không load model)

```bash
$PY train/sft_qwen35.py --model "$MODEL" --output-dir outputs/sft_dryrun --dry-run
```

Kết quả đã kiểm tra trên máy:

```text
total=1545  dev=219  train=1326
kept=1326  skipped=0  | 9.3M tokens | 124,527 target tokens/epoch
length: median=6819 p95=9724 max=11403
```

219 dev là các sample có tool call chạm `exchange_rate`, `flights`, `gold_price`, `lottery` (đúng split held-out của team). `dev_ids.json` và `train_ids.json` được ghi vào output dir.

## 3. Chạy train ngầm (bf16, đúng cấu hình yêu cầu)

Cách ngắn nhất: dùng launcher đã đóng gói sẵn môi trường và tham số.

```bash
cd "$TANLM_ROOT"
mkdir -p outputs
nohup bash train/launch_sft.sh > outputs/sft_qwen35.log 2>&1 &
echo $! | tee outputs/sft_qwen35.pid
```

Muốn đổi tham số, truyền thêm (argparse lấy giá trị sau cùng):

```bash
nohup bash train/launch_sft.sh --load-in-4bit > outputs/sft_qwen35.log 2>&1 &
```

Lệnh đầy đủ (không dùng launcher) ở dưới.

```bash
cd "$TANLM_ROOT"

export PYTHONPATH=$ENV_ROOT/qwen35-py310-tfm5.20:$ENV_ROOT/venv-se-py310-torch2.6/lib/python3.10/site-packages
PY=$ENV_ROOT/conda-zac-py310-torch2.6-tfm5.20/bin/python
MODEL=$ENV_ROOT/hf_cache/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a

mkdir -p outputs checkpoints/llm
rm -f outputs/sft_qwen35.log

nohup env \
  CUDA_VISIBLE_DEVICES=0 \
  HF_HOME="$TANLM_ROOT/.cache/huggingface" \
  PYTHONUNBUFFERED=1 \
  PYTHONDONTWRITEBYTECODE=1 \
  "$PY" train/sft_qwen35.py \
    --model "$MODEL" \
    --output-dir checkpoints/llm/qwen3.5_sft_v1 \
    --epochs 2 \
    --lr 1e-4 \
    --rank 16 \
    --lora-alpha 32 \
    --lora-dropout 0.05 \
    --batch-size 1 \
    --grad-accum 8 \
    --max-seq-length 16384 \
    --bf16 \
  > outputs/sft_qwen35.log 2>&1 &

echo $! | tee outputs/sft_qwen35.pid
```

Theo dõi:

```bash
tail -f outputs/sft_qwen35.log

ps -p "$(cat outputs/sft_qwen35.pid)" -o pid,etime,pcpu,pmem,cmd
```

Nếu GPU 0 đang bị job khác chiếm nhiều VRAM và báo OOM, dùng QLoRA 4-bit (compute vẫn bf16):

```bash
nohup bash train/launch_sft.sh --load-in-4bit > outputs/sft_qwen35.log 2>&1 &
echo $! | tee outputs/sft_qwen35.pid
```

## 4. Export merged checkpoint

Sau khi train xong (hoặc sau epoch 1 nếu muốn thử):

```bash
cd "$TANLM_ROOT"

export PYTHONPATH=$ENV_ROOT/qwen35-py310-tfm5.20:$ENV_ROOT/venv-se-py310-torch2.6/lib/python3.10/site-packages
PY=$ENV_ROOT/conda-zac-py310-torch2.6-tfm5.20/bin/python
MODEL=$ENV_ROOT/hf_cache/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a

nohup env CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
  "$PY" train/export_model.py \
    --base "$MODEL" \
    --adapter checkpoints/llm/qwen3.5_sft_v1 \
    --output checkpoints/llm/qwen3.5_sft_v1/merged \
    --check \
  > outputs/export_qwen35.log 2>&1 &

echo $! | tee outputs/export_qwen35.pid
```

Layout sau export:

```text
checkpoints/llm/qwen3.5_sft_v1/
  adapter_config.json
  adapter_model.safetensors
  tokenizer.json
  chat_template.jinja
  epoch1/                 # adapter từng epoch
  epoch2/
  merged/                 # full Qwen3.5-4B đã merge
    config.json
    model-0000x-of-0000x.safetensors
    tokenizer.json
```

Dùng cho inference:

```yaml
llm:
  name: qwen
  model_path: checkpoints/llm/qwen3.5_sft_v1/merged
  adapter_path: ""
  options:
    merge_adapter: false   # đã merge sẵn
    enable_thinking: false
```

## 5. Ghi chú kỹ thuật

- **Loss mask:** `labels=-100` cho system/user/tool; chỉ token assistant (tool call XML + `Xong.`) được tính loss.
- **`logits_to_keep`:** lm_head 248K vocab chỉ chạy trên các vị trí có target, tránh logits 16K×248K gây OOM.
- **Batch = 1:** collator hiện chỉ hỗ trợ batch 1 vì mỗi sample có vị trí target khác nhau; đúng với yêu cầu `per_device_train_batch_size=1`.
- **Gradient checkpointing** bật mặc định; `use_cache=False`.
- **Chat template:** `apply_chat_template(..., tools=..., enable_thinking=False)`, output XML `<tool_call><function=...>` giống lúc inference.
- **Số liệu đã smoke test:** bf16, 1 step, seq 8.970 token, loss 0.2945; forward/backward/save adapter chạy được trên GPU 24 GB hiện tại. Chưa chạy full 2 epoch.

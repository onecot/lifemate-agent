# LifeMate modular pipeline

Khung pipeline dạng plug-in cho bài thi ZaloAI LifeMate. Mỗi thành phần
(ASR, agent, validator/grounding) được tách khỏi luồng chạy chính và có thể
thay thế bằng implementation thật mà không sửa `infer.py`.

## Cấu trúc

```
tanlm/
├── configs/
│   ├── default.yaml          # dummy, chạy dry-run ngay
│   ├── experiment_real.yaml  # ZipFormer + Qwen2.5 base
│   ├── exp_base_best_asr.yaml
│   ├── exp_hienpd_sft.yaml
│   ├── exp_duytk_sft.yaml
│   ├── exp_nguyentl_sft.yaml
│   └── exp_file_asr_nguyentl.yaml
├── checkpoints/              # weights thật (gitignored)
│   ├── asr/
│   └── llm/
├── .cache/huggingface/       # HF_HOME mặc định (gitignored)
├── scripts/
│   ├── download_models.py    # tải weights vào checkpoints/
│   ├── check_models.py       # load thử ASR/LLM
│   └── eval_local.py         # chấm State Hash / P-R-F1 trên train hoặc val
├── src/
│   ├── types.py              # ToolEnv Protocol + type aliases
│   ├── config.py             # YAML -> typed dataclasses
│   ├── factory.py            # config -> ASR / Agent / Pipeline
│   ├── pipeline.py           # LifeMatePipeline: ASR -> Agent -> tools
│   ├── asr/
│   │   ├── base.py           # BaseASR.transcribe(audio_path, sample_id=None)
│   │   ├── dummy.py          # DummyASR (dry-run)
│   │   ├── file_asr.py       # FileASR: tra cứu transcribe*.jsonl
│   │   └── zipformer_asr.py  # ZipFormer TorchScript + RNNT greedy
│   ├── llm/
│   │   ├── base.py           # BaseAgent.run(transcript, context, env) -> (calls, hash)
│   │   ├── dummy.py          # DummyAgent (dry-run)
│   │   ├── qwen_agent.py     # Qwen + ReAct/tool loop
│   │   └── prompt.py         # prompt templates
│   ├── validator/
│   │   ├── validator.py      # validate trước env.call(), drop-args, repair tên tool
│   │   └── grounding.py      # map "nhà"/"công ty"/ID từ context
│   └── utils/
│       ├── checkpoints.py    # resolve / tải checkpoint
│       ├── paths.py          # HF_HOME, PROJECT_ROOT, checkpoints/
│       ├── context.py        # đọc installed_apps / user_profile
│       ├── device.py         # auto -> cuda/cpu
│       ├── io.py             # JSON / JSONL
│       └── yaml_lite.py      # YAML loader không cần PyYAML
├── infer.py                  # entry point, một ToolEnv cho mỗi sample
├── env.sh                    # export HF_HOME cho shell
└── README.md
```

## Cache Hugging Face (`HF_HOME`)

Mặc định của project là:

```text
tanlm/.cache/huggingface/
├── hub/        # snapshot + metadata
├── datasets/
├── assets/
└── xet/
```

Cơ chế được đặt ở 3 lớp:

1. **Trong code**: `src/utils/paths.py::configure_hf_environment()` set
   `HF_HOME`, `HF_HUB_CACHE`, `HF_DATASETS_CACHE`, `HF_ASSETS_CACHE`,
   `HF_XET_CACHE`, `TRANSFORMERS_CACHE` **trước khi** import
   `transformers` / `huggingface_hub`. `infer.py` và các model plug-in gọi hàm
   này trước lazy-import.
2. **Trong config**: `runtime.hf_home: .cache/huggingface`.
3. **Trong shell** (tuỳ chọn): `source env.sh` nếu chạy `huggingface-cli` hoặc
   script bên ngoài. Script này **luôn ép** `HF_HOME` về project default; muốn
   dùng cache khác trong shell hiện tại thì chạy
   `TANLM_HF_HOME=/path/to/cache source env.sh`.

Override khi cần:

```bash
python infer.py --config configs/experiment_real.yaml --hf-home /path/to/cache
# hoặc sửa runtime.hf_home trong YAML
```

## Checkpoints

Weights nằm hoàn toàn trong:

```text
tanlm/checkpoints/asr/zipformer-150m-cr-ctc-rnnt-6000h/
tanlm/checkpoints/llm/Qwen2.5-3B-Instruct/
```

Mỗi model có 2 nguồn:

- `model_path`: thư mục local (ưu tiên);
- `repo_id`: repo Hugging Face để tự tải khi thư mục thiếu/không đầy đủ.

Thứ tự resolve trong `src/utils/checkpoints.py`:

1. local checkpoint đã đủ file -> dùng luôn;
2. local file đơn lẻ (ví dụ `jit_script.pt`) -> dùng luôn;
3. `repo_id` + `model_path` -> `snapshot_download(local_dir=model_path)`;
4. `local_files_only: true` -> báo lỗi rõ ràng, không gọi mạng.

File bắt buộc:

| Model | File |
| --- | --- |
| ZipFormer | `jit_script.pt`, `bpe.model` |
| Qwen | `config.json`, `tokenizer_config.json`, ít nhất một `*.safetensors` hoặc `*.bin` |

## Biến môi trường (khai báo một lần)

Các lệnh bên dưới dùng hai biến này; đường dẫn tùy máy, không hard-code:

```bash
TANLM_ROOT=/path/to/ZaloAI/tanlm   # thư mục dự án
ENV_ROOT="$TANLM_ROOT/../env"      # nơi chứa các venv dùng chung
```

## Chạy dry-run (không cần model)

```bash
cd "$TANLM_ROOT"
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python infer.py --dry-run
```

Mặc định dry-run:

- dùng `DummyASR` + `DummyAgent`;
- chạy `runtime.dry_run_limit` sample (mặc định 3);
- ghi `outputs/submission_dry_run.jsonl`;
- `DummyAgent` gọi tối đa một read tool an toàn (nếu được cài) để kiểm tra
  luồng validate -> call -> state hash.

## Chạy model thật

### 0. Chọn Python có torch/transformers

`tanlm/.venv` chỉ đủ cho dry-run. Model thật cần `torch`, `transformers`,
`sentencepiece`, `soundfile`, `torchaudio`, `huggingface_hub`. Trong workspace
này có thể dùng:

```bash
PY=$ENV_ROOT/venv-se-py310-torch2.6/bin/python
```

Hoặc trỏ `PY` tới virtualenv của bạn.

### 1. Tải weights vào `tanlm/checkpoints/`

```bash
cd "$TANLM_ROOT"
source env.sh

# Kiểm tra cấu hình và đường dẫn, chưa tải
$PY scripts/download_models.py --config configs/experiment_real.yaml --dry-run

# Chỉ tải ASR (~589 MB)
$PY scripts/download_models.py --config configs/experiment_real.yaml --only asr

# Chỉ tải LLM (~5.8 GB)
$PY scripts/download_models.py --config configs/experiment_real.yaml --only llm

# Tải cả hai
$PY scripts/download_models.py --config configs/experiment_real.yaml
```

Kiểm tra lại mà không cần mạng:

```bash
$PY scripts/download_models.py --config configs/experiment_real.yaml --check
```

Nếu repo private/gated:

```bash
export HF_TOKEN=hf_xxx
$PY scripts/download_models.py --config configs/experiment_real.yaml --token "$HF_TOKEN"
```

### 2. Load thử từng model

```bash
# ASR: load + transcribe 1 file
PYTHONDONTWRITEBYTECODE=1 $PY scripts/check_models.py \
  --config configs/experiment_real.yaml \
  --audio Dataset/public_test/audio/public_0002/public_0002.wav

# LLM: load + sinh ngắn (chậm trên CPU)
PYTHONDONTWRITEBYTECODE=1 $PY scripts/check_models.py \
  --config configs/experiment_real.yaml --llm --max-new-tokens 64
```

### 3. Smoke test pipeline 3–5 sample

```bash
# 3 sample, ghi outputs/submission_smoke.jsonl
# (CPU: thêm --max-turns 2 --max-new-tokens 128 để chạy nhanh)
PYTHONDONTWRITEBYTECODE=1 $PY infer.py \
  --config configs/experiment_real.yaml \
  --limit 3 \
  --max-turns 2 \
  --max-new-tokens 128 \
  --output outputs/submission_smoke.jsonl

# 5 sample
PYTHONDONTWRITEBYTECODE=1 $PY infer.py \
  --config configs/experiment_real.yaml \
  --limit 5 \
  --max-turns 2 \
  --max-new-tokens 128 \
  --output outputs/submission_smoke5.jsonl
```

Kiểm tra file output:

```bash
wc -l outputs/submission_smoke.jsonl
head -1 outputs/submission_smoke.jsonl
```

### 4. Chạy toàn bộ public test

```bash
PYTHONDONTWRITEBYTECODE=1 $PY infer.py \
  --config configs/experiment_real.yaml \
  --output outputs/submission_real.jsonl
```

Hoặc dùng `runtime.output_path` trong config (`outputs/submission_real.jsonl`):

```bash
PYTHONDONTWRITEBYTECODE=1 $PY infer.py --config configs/experiment_real.yaml
```

Chạy offline, không cho tự tải:

```bash
PYTHONDONTWRITEBYTECODE=1 $PY infer.py \
  --config configs/experiment_real.yaml \
  --local-files-only \
  --limit 1
```

### 5. Progress bar, verbose và latency

`infer.py` hiển thị progress bar `tqdm` (số sample/giây, ETA) và tự in thống kê
latency khi kết thúc:

```bash
PYTHONDONTWRITEBYTECODE=1 $PY infer.py \
  --config configs/experiment_real.yaml \
  --limit 3 \
  --verbose
```

- `--verbose` / `-v`: in từng sample gồm ASR time, transcript, LLM time,
  tool calls đã gọi và total latency.
- `--latency-warn 25`: cảnh báo các sample có total latency >= 25 giây
  (mặc định 25).
- Cuối run in Mean, Median (p50), p95 và ASR/LLM mean.
- Sample đầu tiên có thể cao hơn vì bao gồm thời gian lazy-load ASR/LLM.
- Nếu môi trường không có `tqdm`, script tự fallback về log `[i/N]`.

### 6. Đánh giá local trên train/validation

`scripts/eval_local.py` chấm theo công thức local của BTC:

```bash
# 1. Tạo submission trên train (hoặc validation có nhãn)
PYTHONDONTWRITEBYTECODE=1 $PY infer.py \
  --config configs/experiment_real.yaml \
  --split train \
  --limit 20 \
  --output outputs/submission_train.jsonl

# 2. Chấm
PYTHONDONTWRITEBYTECODE=1 $PY scripts/eval_local.py \
  --submission outputs/submission_train.jsonl \
  --split train \
  --show-errors 5 \
  --out outputs/eval_local_summary.json
```

Các chỉ số:

- State Hash Match Rate (%).
- Tool-call Micro Precision / Recall / F1.
- Official Mean Score / 100.
- Out-of-scope Match Rate (gold rỗng -> prediction phải rỗng).
- `sys.ask_missing_info` Match Rate.

Mặc định script chỉ chấm các ID trùng giữa submission và labels và cảnh báo nếu
thiếu/thừa; dùng `--strict` để bắt buộc submission phủ đủ toàn bộ labels.

Lưu ý: `public_test` không có nhãn, nên chỉ chấm được trên `train` hoặc một
split validation có `label.tool_calls`. Submission phải được sinh trên cùng
split/ID với file nhãn.

### 7. Checkpoint SFT của thành viên

Các config so sánh weights đã tạo:

- `configs/exp_base_best_asr.yaml`
- `configs/exp_hienpd_sft.yaml`
- `configs/exp_duytk_sft.yaml`
- `configs/exp_nguyentl_sft.yaml`
- `configs/exp_file_asr_nguyentl.yaml` (FileASR + nguyentl SFT)

`QwenAgent` hỗ trợ thêm `llm.adapter_path` cho PEFT/LoRA. Kết quả quét weights,
trạng thái quyền đọc và bảng so sánh nằm trong
`reports/sft_weights_comparison.md`.

### 8. v3: Qwen3.5-4B SFT + native tool calling

- Config public: `configs/exp_v3_qwen35_sft.yaml`
  (FileASR + `checkpoints/llm/qwen3.5_sft_v1/merged`, native Qwen3.5 XML,
  `max_turns=8`, `max_seconds=28`).
- Config dev 219 mẫu gold-text: `configs/dev_v3_qwen35_sft.yaml`.
- SFT: `train/README.md`, log `outputs/sft_qwen35.log`; adapter được merge bằng
  `train/export_model.py` (hoặc watcher `scripts/wait_and_export.sh`).
- Hard guards: `DROP_ARGS`, `IdGuard`, validate-before-call, cache call lặp.
- Kiểm chứng parity prompt/tool schema với formatter huấn luyện và audit guard
  trên toàn bộ gold train: `reports/v3_agent_validation.md`.
- Test: `python -m unittest discover -s tests -v` (17 test).

## Cấu hình

`configs/experiment_real.yaml`:

| Khóa | Ý nghĩa |
| --- | --- |
| `asr.name` | `zipformer` |
| `asr.model_path` | `checkpoints/asr/zipformer-150m-cr-ctc-rnnt-6000h` |
| `asr.transcribe_path` | JSONL transcript cache cho `asr.name: file` (tuỳ chọn) |
| `asr.repo_id` | `hynt/ZipFormer-150M-CR-CTC-RNNT-6000h` |
| `asr.options.bpe_path` | `checkpoints/asr/.../bpe.model` |
| `llm.name` | `qwen` |
| `llm.model_path` | `checkpoints/llm/Qwen2.5-3B-Instruct` |
| `llm.adapter_path` | thư mục PEFT/LoRA adapter (tuỳ chọn) |
| `llm.repo_id` | `Qwen/Qwen2.5-3B-Instruct` |
| `llm.device` | `auto`, `cpu`, `cuda:0`, ... |
| `llm.max_turns` | số lượt tool tối đa (mặc định 8) |
| `llm.temperature` | 0 = greedy |
| `llm.max_new_tokens` | ngân sách sinh mỗi lượt |
| `llm.max_seconds` | ngân sách LLM mềm mỗi mẫu, 0 = không giới hạn (v3 dùng 28 s) |
| `llm.options.torch_dtype` | `auto`, `float32`, `float16`, `bfloat16` |
| `llm.options.attn_implementation` | `sdpa`, `flash_attention_2`, ... |
| `validator.drop_optional_arguments` | bỏ tham số tuỳ chọn mà gold hiếm khi truyền (`DROP_ARGS`) |
| `runtime.max_turns` | override `llm.max_turns` (v3 dùng 8) |
| `runtime.batch_size` | dành cho batch loop tương lai; skeleton chạy tuần tự |
| `runtime.hf_home` | cache HF, mặc định `.cache/huggingface` |

`--dry-run` luôn ép `asr.name=dummy` và `llm.name=dummy`, bất kể YAML.

## Lưu ý phần cứng

- ZipFormer 150M: ~589 MB weights, chạy tốt trên CPU.
- Qwen2.5-3B: ~6 GB ở bf16/fp16, ~12 GB ở fp32.
- Nếu GPU không đủ VRAM, đặt `llm.device: cpu` hoặc
  `llm.options.device_map: auto` (cần `accelerate`).
- Code có fallback: nếu `.to(cuda)` OOM, Qwen tự chuyển sang CPU (chậm hơn).

## Thêm plug-in mới

### ASR

1. Tạo class kế thừa `src.asr.base.BaseASR`.
2. Implement `transcribe(self, audio_path: str, sample_id: str | None = None) -> str`.
3. Thêm nhánh vào `build_asr()` trong `src/factory.py`.

### Agent

1. Tạo class kế thừa `src.llm.base.BaseAgent`.
2. Implement `run(self, transcript, context, env) -> (tool_calls, state_hash)`.
3. Dùng `ToolExecutor(env, catalog)` để validate trước khi gọi tool.
4. Thêm nhánh vào `build_agent()` trong `src/factory.py`.

Agent **không** tự tạo `ToolEnv`; session được truyền vào từ `infer.py`.

## Validator & grounding

`ToolExecutor` trong `src/validator/validator.py`:

- `prepare()`: sửa tên tool (nếu chắc chắn), grounding, bỏ tham số rỗng;
- `validate()`: gọi `env.validate()`;
- `call()`: chỉ gọi `env.call()` khi `validate()` trả về `ok=True`.

`src/validator/grounding.py` chỉ map những giá trị có thật trong context:

- `"nhà"`, `"về nhà"` -> `user_profile.home_address`;
- `"công ty"`, `"cơ quan"` -> `user_profile.work_address`;
- `"thành phố"`, `"Sài Gòn"` -> `user_profile.city`;
- `"tôi"`, `"mình"` -> tên/phone/email tương ứng nếu tool yêu cầu.

Giá trị không khớp được giữ nguyên; không bịa ID/địa chỉ.

## Định dạng submission

Mỗi dòng:

```json
{"id": "public_0002", "tool_calls": [{"name": "smart_home.get_status", "arguments": {}}], "state_hash": "..."}
```

`tool_calls` lấy từ `env.get_tool_calls()` (gồm cả call bị từ chối, nếu có).
`state_hash` lấy từ `env.get_state_hash()` sau khi agent chạy xong.

## An toàn dữ liệu

- Mọi file sinh ra bởi project nằm trong `tanlm/`:
  `.cache/huggingface/`, `checkpoints/`, `outputs/`, `submission*.jsonl`.
- `sys.dont_write_bytecode = True` trước khi import `zaic_tools` để không tạo
  `__pycache__` trong `Dataset/`.
- Không đọc trực tiếp `state.json`; mọi dữ liệu đi qua `ToolEnv`.

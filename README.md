# LifeMate modular pipeline

Khung pipeline dạng plug-in cho bài thi ZaloAI LifeMate. Mỗi thành phần
(ASR, agent, validator/grounding) được tách khỏi luồng chạy chính và có thể
thay thế bằng implementation thật mà không sửa `infer.py`.

## Cấu trúc

```
tanlm/
├── configs/                  # dummy, real, SFT v2/v3, vLLM v4, ablation dev A/B/C/D
├── checkpoints/              # weights thật (gitignored)
├── .cache/huggingface/       # HF_HOME mặc định (gitignored)
├── .venv/                    # env chính Python 3.10 (gitignored)
├── .venv-vllm/               # env vLLM Python 3.12 (gitignored)
├── requirements.txt          # torch/transformers/ASR/UI (main env)
├── requirements-vllm.txt     # vLLM 0.32 (py312, Linux GPU)
├── outputs/                  # submission, trace, log (gitignored)
├── scripts/
│   ├── setup_env.sh          # tạo .venv / .venv-vllm trong tanlm/
│   ├── download_models.py    # tải weights vào checkpoints/
│   ├── check_models.py       # load thử ASR/LLM
│   ├── eval_local.py         # chấm State Hash / P-R-F1 trên train/dev
│   ├── make_ui.py            # HTML trace/eval inspector tự chứa
│   ├── inspect_ui.py         # Streamlit inspector (tuỳ chọn)
│   ├── prepare_dev_eval.py   # dựng dev 219 mẫu gold-text
│   ├── prepare_mtp_checkpoint.py  # khôi phục mtp.* cho vLLM MTP2
│   ├── run_dev_ablation.sh   # ma trận A/B/C/D trên dev 219
│   ├── retry_vllm_ablation.sh  # retry riêng 2 arm vLLM
│   ├── summarize_ablation.py # tổng hợp score/lỗi/latency theo arm
│   └── wait_and_export.sh    # chờ SFT xong rồi merge adapter
├── train/
│   ├── sft_qwen35.py         # LoRA SFT Qwen3.5 (native tool format)
│   ├── qwen35_format.py      # formatter dùng chung với inference
│   ├── export_model.py       # merge adapter -> merged/
│   └── launch_sft.sh         # wrapper nohup cho SFT
├── tests/                    # unittest: agent, guard, context, progress
├── reports/                  # audit, validation, lịch sử submission, reports/ui/
├── src/
│   ├── types.py              # ToolEnv Protocol + type aliases
│   ├── config.py             # YAML -> typed dataclasses
│   ├── factory.py            # config -> ASR / Agent / Pipeline
│   ├── pipeline.py           # LifeMatePipeline: ASR -> Agent -> tools
│   ├── asr/                  # base, dummy, file_asr, zipformer_asr
│   ├── llm/                  # base, dummy, qwen_agent, vllm_agent, prompt
│   ├── validator/            # validator, guards, grounding
│   └── utils/                # checkpoints, paths, context, device, io, progress, yaml_lite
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

### 0. Tạo môi trường tự chứa trong `tanlm/`

Các package nằm trong `tanlm/.venv` (Python 3.10: torch/transformers/ASR/UI)
và `tanlm/.venv-vllm` (Python 3.12: vLLM 0.32). Cả hai đều bị gitignore.

```bash
cd tanlm

# Env chính: torch + transformers + ASR + eval + Streamlit
./scripts/setup_env.sh

# Trên Linux GPU, cài thêm vLLM (Python 3.12):
WITH_VLLM=1 ./scripts/setup_env.sh

source .venv/bin/activate
PY=$PWD/.venv/bin/python
$PY -V
```

`requirements.txt` dùng torch CPU trên cả Linux/macOS để env nhẹ và portable;
GPU serving dùng `.venv-vllm`/`requirements-vllm.txt` (Linux/NVIDIA), còn
transformers/ASR có thể dùng env CUDA sẵn có nếu cần tốc độ. Nên dùng Python
3.10–3.12; nếu `python3` trên máy là 3.13:

```bash
PYTHON=python3.12 ./scripts/setup_env.sh
```

Nếu không muốn dùng script:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -U pip setuptools wheel
.venv/bin/python -m pip install -r requirements.txt
```

Nếu cần transformers/ASR chạy trên GPU Linux (thay cho torch CPU):

```bash
.venv/bin/python -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  --force-reinstall torch==2.6.0+cu124 torchaudio==2.6.0+cu124
```

Trong workspace dùng chung vẫn có thể trỏ `PY` tới env có sẵn
(`$ENV_ROOT/venv-se-py310-torch2.6/bin/python`), nhưng cách tự chứa là
`tanlm/.venv`.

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
- Nếu môi trường không có `tqdm`, script tự fallback về log `[i/N]` (không có
  ký tự `\r` khi redirect ra file).
- `--trace-output PATH`: ghi trace từng sample (mặc định `outputs/trace.jsonl`);
  trace có `stop_reason`, prompt/generated tokens từng turn, rejected calls,
  dropped args, cache hit, context trim và metrics vLLM/MTP.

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
- Test: `python -m unittest discover -s tests -v` (44 test: agent, guard, context guard, ablation policy, vLLM config, progress).

### 9. v4: vLLM + MTP2 speculative decoding

- Config: `configs/exp_v4_vllm.yaml` (FileASR, native tool calling, 8 turns,
  cùng Guard P0 và trace như v3).
- Runtime: Python 3.12 vLLM env tự chứa
  `.venv-vllm/bin/python` (tạo bằng `WITH_VLLM=1 ./scripts/setup_env.sh`);
  fallback env dùng chung `env/vllm-py312/.../bin/python`.
- MTP head: bản merge v3 được tạo bằng `AutoModelForCausalLM` nên thiếu
  `mtp.*`. Chạy một lần:
  ```bash
  .venv-vllm/bin/python \
    scripts/prepare_mtp_checkpoint.py \
    --checkpoint checkpoints/llm/qwen3.5_sft_v1/merged
  ```
  Script thêm shard MTP thứ ba, giữ nguyên bytes của hai shard text và backup
  index cũ thành `model.safetensors.index.json.pre_mtp`.
- Serving: `vllm 0.32`, `enable_prefix_caching=True`,
  `gpu_memory_utilization=0.45` (agent tự hạ theo VRAM trống;
  `gpu_memory_reserve_gib=1.5` mặc định, hạ 0.75 khi GPU bận),
  `speculative_config={"method": "mtp",
  "num_speculative_tokens": 2}`, `enforce_eager=True` để tránh OOM CUDA graph
  trên GPU chia sẻ.
- Smoke:
  ```bash
  .venv-vllm/bin/python \
    infer.py --config configs/exp_v4_vllm.yaml --limit 3
  ```
  Trace chi tiết ghi ở `outputs/trace.jsonl` (prompt tokens từng turn,
  `stop_reason`, rejected calls, dropped args, cache hit, MTP metrics).
- **Public Test v4: 58.91000 / 100** (full 634, 0 failed). Latency: mean
  **4.715s**, median **4.324s**, p95 **8.446s**, max **12.557s**; 0 sample
  ≥25s. Log: `outputs/log_public_v4_vllm.txt`, trace:
  `outputs/trace_public_v4_vllm.jsonl`. Bản nộp copy ra root
  (`submission_public_v4_vllm.jsonl`); `infer.py` ghi vào `outputs/` theo
  `runtime.output_path`.

### 10. Ablation dev A/B/C/D (2026-11-01)

Ma trận trên dev 219 mẫu (gold transcript), cùng model/8 turn/22s:

| Arm | Backend | DROP_ARGS | Dev score | State hash | p50 / p95 |
|---|---|---|---:|---:|---:|
| A | transformers | v3 (bỏ vô điều kiện) | 54.07 | 63.93% | 19.49 / 24.30s |
| B | transformers | v4 (giữ nếu user nói) | 54.13 | 63.93% | 19.63 / 24.23s |
| C | vLLM + MTP2 | v4 | **65.75** | **75.80%** | 5.19 / 8.83s |
| D | vLLM + MTP2 | v3 | 65.11 | 74.89% | 5.16 / 8.83s |

Đọc kết quả: serving bundle +11 điểm trên dev; conditional `DROP_ARGS` +0.64
(C vs D) và +0.06 (B vs A). Ma trận **không tách riêng MTP2** (C/D gộp cả
prefix caching). Chi tiết + kế hoạch v5: `reports/v4_ablation_and_v5_plan.md`.

- Config: `configs/ablation_dev_{A,B,C,D}.yaml`; bản `*_flexible.yaml` chỉ hạ
  `gpu_memory_reserve_gib` xuống 0.75 khi GPU bận.
- Chạy lại: `scripts/run_dev_ablation.sh` (A/B/C/D) hoặc
  `RETRY_TAG=retry2 scripts/retry_vllm_ablation.sh` (chỉ C/D).
- Tổng hợp: `python scripts/summarize_ablation.py` (tự chọn thư mục retry mới
  nhất của mỗi arm, in JSONL kèm `artifact`).

### 11. Web UI soi trace / eval

Có hai lựa chọn: `make_ui.py` để mở nhanh một file HTML tự chứa, hoặc
`inspect_ui.py` khi cần dashboard Streamlit đầy đủ.

#### 11.1 Static self-contained (`scripts/make_ui.py`)

Sinh **một file HTML duy nhất**, nhúng JSON + CSS/JS inline và render theo
trang (40 sample/trang). Không cần HTTP server, không CDN, không thư viện
ngoài; mở trực tiếp bằng `file://`.

```bash
cd tanlm

python scripts/make_ui.py \
  --trace outputs/trace_public_v4_vllm.jsonl \
  --submission submission_public_v4_vllm.jsonl \
  --split-file ../Dataset/public_test/public_test.jsonl \
  --out reports/ui/inspect.html
```

Mở `reports/ui/inspect.html` bằng trình duyệt. `--out` mặc định là
`reports/ui/inspect.html`; script từ chối ghi ra ngoài `tanlm/`.

Với train/dev có nhãn, thêm eval để xem gold state hash/score:

```bash
python scripts/make_ui.py \
  --trace outputs/ablation/A_transformers_v3/trace.jsonl \
  --submission outputs/ablation/A_transformers_v3/submission.jsonl \
  --split-file outputs/dev_eval/dev/dev.jsonl \
  --eval outputs/ablation/A_transformers_v3/eval.json \
  --out reports/ui/inspect_dev.html
```

Nếu bỏ `--eval`, script tự dùng `eval.json` nằm cạnh `submission.jsonl`.

Input:

- `--trace` (bắt buộc): `trace.jsonl`;
- `--submission` (tuỳ chọn): đối chiếu **trace ↔ submission** và calls;
- `--split-file` (tuỳ chọn): join `context`, `history`, `label.tool_calls`,
  audio;
- `--eval` (tuỳ chọn): `eval.json` của train/dev, cung cấp gold state hash,
  score, M/U/G và gold calls. Nếu không truyền, script tự dùng `eval.json`
  cạnh `submission.jsonl` (nếu có);
- `--out`: file HTML; `--title`: tiêu đề trang.

Tính năng:

- Header: số sample, latency mean/p50/p95/max, tổng tool calls, phân bố
  `stop_reason`, guards, trace↔submission, gold eval (nếu có);
- Filter: search `sample_id`/transcript/tool; stop reason; có/không rejected;
  có/không dropped args; app domain; gold/eval (nếu có); sort latency/id/số
  call; phân trang 40;
- Card: transcript, **raw audio** + `dataset audio_text` (nếu có), history
  turns kèm audio, context/profile, bảng ReAct Turns (prompt, generated,
  raw/proposed calls), Guard Panel (`IdGuard`, `Validate`, `DROP_ARGS` + lý do),
  Executed Calls, hash và Gold evaluation;
- **Phân biệt rõ:** `trace ↔ submission` chỉ là kiểm tra consistency, không
  phải gold. Public test **không có gold state hash** nên hiển thị `n/a`; gold
  chỉ có khi chạy train/dev với `--eval`;
- Trace hiện không lưu raw model text: UI ghi chú và hiển thị các call đề xuất;
  executed calls nằm ở bảng riêng;
- Audio dùng URL tương đối từ vị trí HTML, **không được nhúng** vào file.
  Player tự thử các path `../../../`, `../../`, `../` để hợp cả layout `Dataset`
  nằm trong repo hoặc cạnh repo. Nếu vẫn lỗi (đặc biệt trên macOS với
  `file://`), serve từ repo root (`ZaloAI/`) qua HTTP; copy riêng file HTML
  sang máy khác sẽ mất audio.

Artifact mẫu: `reports/ui/inspect.html` (634 sample v4, ~3,1 MB).

#### 11.2 Streamlit (`scripts/inspect_ui.py`)

Streamlit đã có trong `requirements.txt` của `.venv`. Chạy từ `tanlm/`
(đã test với Streamlit 1.65):

```bash
source .venv/bin/activate
streamlit run scripts/inspect_ui.py --server.port 8501
```

Nếu chưa có, cài trong một env nhẹ: `pip install "streamlit>=1.30"`.

Mở `http://localhost:8501`. Nếu chạy trên máy remote, thêm
`--server.address 0.0.0.0`.

UI tự quét `outputs/` và ghép theo `sample_id`:

- `outputs/ablation/*/trace.jsonl` + `submission.jsonl` + `eval.json`;
- top-level `outputs/trace*.jsonl` + `submission_*.jsonl` (fallback cả
  `submission_public_v4_vllm.jsonl` ở root `tanlm/`);
- labels từ `eval.json.summary.labels`, `outputs/dev_eval/dev/dev.jsonl`,
  `train/dev.jsonl` (nếu có), `Dataset/train/train.jsonl` hoặc
  `Dataset/public_test/public_test.jsonl`.

Tính năng: chọn run; multi-select lỗi (`State Mismatch`, `Has Missing Calls`,
`Has Extra Calls`, `Has Wrong Args`, `Has Guard Rejections`); lọc app domain;
tìm theo `sample_id`; bảng overview (Local Score, State Match Rate, F1,
Missing/Extra/Wrong Args, median latency); Gold vs Pred call diff có màu;
trajectory từng turn với prompt tokens, XML dựng lại từ parsed calls, cảnh báo
`IdGuard`/`DROP_ARGS`, và tool observation replay read-only bằng `zaic_tools`
(toggle trong sidebar). Public test không có nhãn gold nên các chỉ số match để
`n/a`; dùng ablation dev A/B/C/D để so sánh Gold vs Pred đầy đủ.

Data loader dùng `@st.cache_data`, chỉ đọc artifact — không sửa pipeline,
`Dataset/` hay file submission.

## Lịch sử version & báo cáo

| Version | Config | Public score | Ghi chú |
|---|---|---:|---|
| v1 | `configs/exp_nguyentl_sft.yaml` | 21.66000 | ZipFormer FT + Qwen2.5-3B SFT |
| v2 | `configs/exp_file_asr_nguyentl.yaml` | 21.77000 | FileASR, cùng LLM v1 |
| v3 | `configs/exp_v3_qwen35_sft.yaml` | 57.62000 | Qwen3.5-4B SFT, native tools, guards |
| **v4** | `configs/exp_v4_vllm.yaml` | **58.91000** | vLLM + MTP2, latency p50 4.324s |

Chi tiết từng lần nộp và artifact: `reports/submission_history.md`.

Báo cáo trong `reports/`:

| File | Nội dung | Trạng thái |
|---|---|---|
| `submission_history.md` | Lịch sử nộp bài, latency, trace/guard summary | **Cập nhật đến v4** |
| `v4_ablation_and_v5_plan.md` | Ablation dev A/B/C/D + alias + kế hoạch v5 | **Mới nhất** |
| `v4_validation.md` | Review code + kiểm chứng số liệu v4 (vLLM/MTP2) | Review v4 |
| `v3_agent_validation.md` | Parity prompt, audit guard, dev harness của v3 | Lịch sử (v3) |
| `deep_pipeline_audit-codex.md` | Audit độc lập pipeline v3 | Lịch sử (v3) |
| `deep_pipeline_audit-deepseek.md` | Audit độc lập pipeline v3 (chi tiết lỗi dev) | Lịch sử (v3) |
| `dataset_analysis.md` | Phân tích phân bố dữ liệu train/public | Tham chiếu |
| `sft_weights_comparison.md` | So sánh checkpoint SFT của thành viên | Tham chiếu |
| `teammates_pipeline_analysis.md` | Pipeline của các thành viên khác | Tham chiếu |
| `team_pipeline_summary.md` | Bảng tổng hợp pipeline đội | Tham chiếu |
| `pipeline_step_by_step.md` | Luồng chạy chi tiết của repo | Tham chiếu |
| `decision_model_potential_analysis-codex.md` | Đánh giá tiềm năng decision model (Laya/Jev) | Nghiên cứu, chưa triển khai |

## Cấu hình

`configs/experiment_real.yaml`:

| Khóa | Ý nghĩa |
| --- | --- |
| `asr.name` | `zipformer` |
| `asr.model_path` | `checkpoints/asr/zipformer-150m-cr-ctc-rnnt-6000h` |
| `asr.transcribe_path` | JSONL transcript cache cho `asr.name: file` (tuỳ chọn) |
| `asr.repo_id` | `hynt/ZipFormer-150M-CR-CTC-RNNT-6000h` |
| `asr.options.bpe_path` | `checkpoints/asr/.../bpe.model` |
| `llm.name` | `qwen` (transformers) hoặc `vllm` (vLLM + MTP2) |
| `llm.model_path` | `checkpoints/llm/Qwen2.5-3B-Instruct` |
| `llm.adapter_path` | thư mục PEFT/LoRA adapter (tuỳ chọn) |
| `llm.repo_id` | `Qwen/Qwen2.5-3B-Instruct` |
| `llm.device` | `auto`, `cpu`, `cuda:0`, ... |
| `llm.max_turns` | số lượt tool tối đa (mặc định 8) |
| `llm.temperature` | 0 = greedy |
| `llm.max_new_tokens` | ngân sách sinh mỗi lượt |
| `llm.max_context_tokens` | cửa sổ prompt tối đa; agent cắt history cũ trước khi vượt ngưỡng (mặc định 16384) |
| `llm.max_seconds` | ngân sách LLM mềm mỗi mẫu, 0 = không giới hạn (v3/v4 dùng 28 s) |
| `llm.options.torch_dtype` | `auto`, `float32`, `float16`, `bfloat16` |
| `llm.options.attn_implementation` | `sdpa`, `flash_attention_2`, ... |
| `llm.options.gpu_memory_utilization` | (vLLM) tỉ lệ VRAM, tự hạ theo VRAM trống |
| `llm.options.speculative_method` | (vLLM) `mtp` hoặc `none` |
| `llm.options.num_speculative_tokens` | (vLLM) số token draft, `2` = MTP2 |
| `llm.options.enforce_eager` | (vLLM) tắt CUDA graph khi GPU chia sẻ |
| `llm.options.gpu_memory_reserve_gib` | (vLLM) VRAM chừa lại khi tính utilization (mặc định 1.5) |
| `validator.drop_optional_arguments` | bỏ tham số tuỳ chọn mà gold hiếm khi truyền (`DROP_ARGS`) |
| `validator.drop_optional_arguments_if_mentioned` | giữ tham số nếu user đã nói (mặc định `true` = v4; `false` = policy v3, chỉ dùng cho ablation) |
| `runtime.max_turns` | override `llm.max_turns`; nếu đặt, giá trị này thắng (v3/v4 dùng 8) |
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
  `.cache/huggingface/`, `checkpoints/`, `outputs/`, `reports/ui/`,
  `submission*.jsonl`. `make_ui.py` từ chối `--out` nằm ngoài `tanlm/`.
- `sys.dont_write_bytecode = True` trước khi import `zaic_tools` để không tạo
  `__pycache__` trong `Dataset/`.
- Không đọc trực tiếp `state.json`; mọi dữ liệu đi qua `ToolEnv`.

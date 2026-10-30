# LifeMate modular pipeline

Khung pipeline dạng plug-in cho bài thi ZaloAI LifeMate. Mỗi thành phần
(ASR, agent, validator/grounding) được tách khỏi luồng chạy chính và có thể
thay thế bằng implementation thật mà không sửa `infer.py`.

## Cấu trúc

```
tanlm/
├── configs/
│   └── default.yaml          # model path, device, max_turns, temperature, batch_size
├── src/
│   ├── types.py              # ToolEnv Protocol + type aliases
│   ├── config.py             # YAML -> typed dataclasses
│   ├── factory.py            # config -> ASR / Agent / Pipeline
│   ├── pipeline.py           # LifeMatePipeline: ASR -> Agent -> tools
│   ├── asr/
│   │   ├── base.py           # BaseASR.transcribe(audio_path) -> str
│   │   ├── dummy.py          # DummyASR (dry-run)
│   │   └── zipformer_asr.py  # khung ZipFormer, lazy import torch
│   ├── llm/
│   │   ├── base.py           # BaseAgent.run(transcript, context, env) -> (calls, hash)
│   │   ├── dummy.py          # DummyAgent (dry-run)
│   │   ├── qwen_agent.py     # khung Qwen + ReAct loop
│   │   └── prompt.py         # prompt templates
│   ├── validator/
│   │   ├── validator.py      # validate trước env.call(), drop-args, repair tên tool
│   │   └── grounding.py      # map "nhà"/"công ty"/ID từ context
│   └── utils/
│       ├── context.py        # đọc installed_apps / user_profile
│       ├── io.py             # JSON / JSONL
│       └── yaml_lite.py      # YAML loader không cần PyYAML
├── infer.py                  # entry point, một ToolEnv cho mỗi sample
└── README.md
```

## Luồng dữ liệu

```
sample JSONL
   │
   ├─ audio ──> BaseASR.transcribe ──> transcript
   │
   └─ context ──┐
                ├─> BaseAgent.run(transcript, context, env)
   transcript ──┘          │
                           ├─ prompt (transcript + context + tool catalog)
                           ├─ Qwen/Dummy chọn tool
                           ├─ Grounder map địa chỉ/ID từ context
                           ├─ ToolExecutor.validate()  (env.validate)
                           ├─ ToolExecutor.call()      (env.call, chỉ khi valid)
                           └─ lặp đến final / max_turns
                                    │
                                    ▼
                    env.get_tool_calls(), env.get_state_hash()
                                    │
                                    ▼
             {"id", "tool_calls", "state_hash"} -> submission.jsonl
```

`infer.py` tạo **đúng một** `ToolEnv(split, sample_id, root=...)` cho mỗi
sample. Không đọc trực tiếp `state.json`; mọi dữ liệu đi qua tool.

## Chạy dry-run

Không cần torch/transformers/model:

```bash
cd tanlm
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python infer.py --dry-run
```

Mặc định dry-run:

- dùng `DummyASR` + `DummyAgent`;
- chạy `runtime.dry_run_limit` sample (mặc định 3);
- ghi `outputs/submission_dry_run.jsonl`;
- `DummyAgent` gọi tối đa một read tool an toàn (nếu được cài) để kiểm tra
  luồng validate -> call -> state hash.

Chạy toàn bộ public test với model thật (sau khi đổi `asr.name: zipformer`
và `llm.name: qwen` trong config, hoặc trỏ `--config` tới config thật):

```bash
cd tanlm
python infer.py --split public_test --output submission.jsonl
```

Lưu ý: `configs/default.yaml` cố ý để `dummy` để clone về là chạy được ngay.
Các plug-in thật cần `torch`, `transformers` và checkpoint tương ứng; phần load
model được lazy-import nên môi trường không có các thư viện này vẫn chạy được
dry-run.

Hoặc smoke test 5 sample:

```bash
python infer.py --limit 5 --output /tmp/submission.jsonl
```

## Cấu hình

`configs/default.yaml`:

| Khóa | Ý nghĩa |
| --- | --- |
| `asr.name` | `dummy` hoặc `zipformer` |
| `asr.model_path`, `asr.device` | checkpoint và thiết bị |
| `llm.name` | `dummy` hoặc `qwen` |
| `llm.model_path`, `llm.device` | checkpoint và thiết bị |
| `llm.max_turns` | số lượt tool tối đa |
| `llm.temperature` | 0 = greedy |
| `llm.max_new_tokens` | ngân sách sinh mỗi lượt |
| `runtime.batch_size` | dành cho batch loop tương lai; skeleton chạy tuần tự |
| `runtime.dry_run_limit` | số sample mặc định của `--dry-run` |

`--dry-run` luôn ép `asr.name=dummy` và `llm.name=dummy`, bất kể YAML.

## Thêm plug-in mới

### ASR

1. Tạo class kế thừa `src.asr.base.BaseASR`.
2. Implement `transcribe(self, audio_path: str) -> str`.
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

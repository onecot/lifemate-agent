"""Focused tests for the v3 agent, guards, prompt parity and history ASR.

Run from ``tanlm/`` with the training environment (it provides ``num2words``)::

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

TANLM = Path(__file__).resolve().parents[1]
DATASET = TANLM.parent / "Dataset"
if str(TANLM) not in sys.path:
    sys.path.insert(0, str(TANLM))

from src.asr.file_asr import FileASR  # noqa: E402
from src.config import (  # noqa: E402
    ASRConfig,
    AppConfig,
    ConfigError,
    LLMConfig,
    RuntimeConfig,
    ValidatorConfig,
    load_config,
)
from src.llm.prompt import (  # noqa: E402
    build_native_messages,
    build_native_system_prompt,
    native_tool_schemas,
)
from src.llm.qwen_agent import QwenAgent, parse_turn  # noqa: E402
from src.pipeline import LifeMatePipeline  # noqa: E402
from src.validator.grounding import ground_arguments  # noqa: E402
from src.validator.guards import (  # noqa: E402
    DROP_ARGS,
    IdGuard,
    drop_optional_arguments,
)
from src.validator.validator import ToolExecutor  # noqa: E402

try:
    import num2words  # noqa: F401

    HAVE_NUM2WORDS = True
except ImportError:  # pragma: no cover - system python without the training env
    HAVE_NUM2WORDS = False


class FakeEnv:
    """Minimal ``ToolEnv`` for agent-loop tests."""

    def __init__(
        self,
        allowed: set[str] | None = None,
        results: dict[str, dict] | None = None,
        required: dict[str, set[str]] | None = None,
    ) -> None:
        self.allowed = set(allowed or [])
        self.results = dict(results or {})
        self.required = {key: set(value) for key, value in (required or {}).items()}
        self.calls: list[dict] = []

    def validate(self, name: str, arguments: dict | None = None) -> dict:
        args = dict(arguments or {})
        if self.allowed and name not in self.allowed:
            return {"ok": False, "error": f"unknown tool {name}"}
        missing = sorted(self.required.get(name, set()) - set(args))
        if missing:
            return {"ok": False, "error": f"missing required {missing}"}
        return {"ok": True}

    def call(self, name: str, arguments: dict | None = None) -> dict:
        self.calls.append({"name": name, "arguments": dict(arguments or {})})
        result = self.results.get(name, {"ok": True})
        return dict(result) if isinstance(result, dict) else {"ok": True}

    def get_tool_calls(self) -> list[dict]:
        return list(self.calls)

    def get_state_hash(self) -> str:
        return f"hash-{len(self.calls)}"


def tool(
    name: str,
    properties: dict | None = None,
    required: list[str] | None = None,
    description: str = "test tool",
) -> dict:
    return {
        "name": name,
        "kind": "read",
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties or {},
            "required": required or [],
        },
        "returns": "ok",
    }


def catalog(*tools: dict) -> dict:
    return {
        "apps": [
            {
                "id": "test_app",
                "name_vi": "Ứng dụng thử",
                "description": "test app",
                "tools": list(tools),
            }
        ]
    }


def context(tool_names: list[str]) -> dict:
    return {
        "current_time": "2026-11-02T08:00:00+07:00",
        "timezone": "Asia/Ho_Chi_Minh",
        "location": {"lat": 16.0544, "lng": 108.2022},
        "user_profile": {
            "name": "Lan",
            "home_address": "1 Nguyễn Văn Linh, Đà Nẵng",
            "work_address": "2 Bạch Đằng, Đà Nẵng",
            "city": "Đà Nẵng",
        },
        "installed_apps": {"test_app": {"tools": list(tool_names)}},
    }


def xml_call(name: str, parameters: str = "") -> str:
    return (
        "<tool_call>\n"
        f"<function={name}>\n"
        f"{parameters}"
        "</function>\n"
        "</tool_call>"
    )


class TestParseTurn(unittest.TestCase):
    def test_native_multi_call_and_types(self) -> None:
        schemas = {
            "home_energy.set_alert": {
                "type": "function",
                "function": {
                    "name": "home_energy.set_alert",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "threshold_kwh": {"type": "integer"},
                            "enabled": {"type": "boolean"},
                            "params": {"type": "array"},
                        },
                    },
                },
            },
            "sms.send": {
                "type": "function",
                "function": {
                    "name": "sms.send",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "contact_id": {"type": "string"},
                            "content": {"type": "string"},
                        },
                    },
                },
            },
        }
        raw = (
            xml_call(
                "home_energy.set_alert",
                "<parameter=threshold_kwh>\n350\n</parameter>\n"
                "<parameter=enabled>\nTrue\n</parameter>\n"
                '<parameter=params>\n["time", "amount"]\n</parameter>\n',
            )
            + "\n"
            + xml_call(
                "sms.send",
                "<parameter=contact_id>\nc_08\n</parameter>\n"
                "<parameter=content>\n123\n</parameter>\n",
            )
        )

        reply, calls, final = parse_turn(raw, schemas)

        self.assertEqual(reply, "")
        self.assertIsNone(final)
        self.assertEqual([call["tool"] for call in calls], ["home_energy.set_alert", "sms.send"])
        self.assertEqual(calls[0]["arguments"]["threshold_kwh"], 350)
        self.assertIs(calls[0]["arguments"]["enabled"], True)
        self.assertEqual(calls[0]["arguments"]["params"], ["time", "amount"])
        # A string-typed parameter that looks numeric must stay a string.
        self.assertEqual(calls[1]["arguments"]["content"], "123")

    def test_json_multi_call_fallback(self) -> None:
        raw = json.dumps(
            {
                "tool_calls": [
                    {
                        "function": {
                            "name": "a.b",
                            "arguments": json.dumps({"x": 1}),
                        }
                    },
                    {
                        "function": {
                            "name": "c.d",
                            "arguments": {"y": 2},
                        }
                    },
                ]
            }
        )

        _, calls, final = parse_turn(raw)

        self.assertIsNone(final)
        self.assertEqual(calls, [{"tool": "a.b", "arguments": {"x": 1}}, {"tool": "c.d", "arguments": {"y": 2}}])

    def test_final_shapes(self) -> None:
        self.assertEqual(parse_turn("Xong.", {}), ("Xong.", [], None))
        self.assertEqual(parse_turn('{"final": "Đã xong"}', {}), ("Đã xong", [], "Đã xong"))


class TestGuards(unittest.TestCase):
    def test_drop_args_respects_required(self) -> None:
        weather = tool(
            "weather.get_forecast",
            {"date": {"type": "string"}, "location": {"type": "string"}},
            ["date"],
        )

        self.assertEqual(
            drop_optional_arguments(
                "weather.get_forecast",
                {"date": "2026-11-03", "location": "Đà Nẵng"},
                {"weather.get_forecast": weather},
            ),
            {"date": "2026-11-03"},
        )
        self.assertEqual(
            drop_optional_arguments(
                "weather.get_forecast",
                {"date": "2026-11-03", "location": "Đà Nẵng"},
                {"weather.get_forecast": {**weather, "parameters": {**weather["parameters"], "required": ["date", "location"]}}},
            ),
            {"date": "2026-11-03", "location": "Đà Nẵng"},
        )

    def test_place_grounding(self) -> None:
        ctx = context([])
        self.assertEqual(
            ground_arguments("maps.search_place", {"near": "nhà"}, ctx),
            {"near": ctx["user_profile"]["home_address"]},
        )
        self.assertEqual(
            ground_arguments("ride_hailing.book", {"pickup": "công ty"}, ctx),
            {"pickup": ctx["user_profile"]["work_address"]},
        )
        # An explicit other city must not be replaced by the profile's city.
        self.assertEqual(
            ground_arguments("weather.get_current", {"location": "tp hcm"}, ctx),
            {"location": "tp hcm"},
        )

    def test_id_guard_existence_and_kind(self) -> None:
        guard = IdGuard.from_context(
            {
                "history": [
                    {
                        "role": "assistant",
                        "tool_calls": [],
                        "tool_results": [
                            {
                                "ok": True,
                                "contacts": [{"id": "c_08", "name": "Sếp Dũng"}],
                                "beneficiaries": [{"id": "ben_01"}],
                                "accounts": [{"id": "acc_01"}],
                            }
                        ],
                    }
                ]
            }
        )

        self.assertIsNone(guard.check({"contact_id": "c_08"}))
        self.assertIsNone(guard.check({"beneficiary_id": "ben_01"}))
        self.assertIsNone(guard.check({"from_account_id": "acc_01"}))
        self.assertIn("not in any earlier result", guard.check({"device_id": "light_bep_01"}))
        self.assertIn("not a beneficiary_id", guard.check({"beneficiary_id": "c_08"}))
        self.assertIn("not a event_id", guard.check({"event_id": "c_08"}))

    def test_rejected_id_never_reaches_env_call(self) -> None:
        sms = tool(
            "sms.send",
            {"contact_id": {"type": "string"}, "content": {"type": "string"}},
            ["contact_id", "content"],
        )
        banking = tool(
            "banking.transfer",
            {
                "from_account_id": {"type": "string"},
                "beneficiary_id": {"type": "string"},
                "amount": {"type": "integer"},
            },
            ["from_account_id", "beneficiary_id", "amount"],
        )
        spec = catalog(sms, banking)
        env = FakeEnv(
            allowed={"sms.send", "banking.transfer"},
            required={"sms.send": {"contact_id", "content"}, "banking.transfer": {"from_account_id", "beneficiary_id", "amount"}},
        )
        guard = IdGuard()
        guard.add_value(
            {
                "contacts": [{"id": "c_08"}],
                "beneficiaries": [{"id": "ben_01"}],
                "accounts": [{"id": "acc_01"}],
            }
        )
        executor = ToolExecutor(env, spec, id_guard=guard)

        rejected = executor.call_prepared(
            "sms.send", {"contact_id": "c_99", "content": "hi"}
        )
        self.assertFalse(rejected.executed)
        self.assertIn("not in any earlier result", rejected.validation.error or "")
        self.assertEqual(env.calls, [])

        wrong_kind = executor.call_prepared(
            "banking.transfer",
            {"from_account_id": "acc_01", "beneficiary_id": "c_08", "amount": 5},
        )
        self.assertFalse(wrong_kind.executed)
        self.assertIn("not a beneficiary_id", wrong_kind.validation.error or "")
        self.assertEqual(env.calls, [])

        accepted = executor.call_prepared(
            "sms.send", {"contact_id": "c_08", "content": "hi"}
        )
        self.assertTrue(accepted.executed)
        self.assertEqual(env.calls, [{"name": "sms.send", "arguments": {"contact_id": "c_08", "content": "hi"}}])

    @unittest.skipUnless(HAVE_NUM2WORDS, "requires the training environment")
    def test_train_gold_ids_pass_guard(self) -> None:
        with (DATASET / "train/train.jsonl").open(encoding="utf-8") as handle:
            items = [json.loads(line) for line in handle]
        missing: list[tuple] = []
        wrong_kind: list[tuple] = []
        for item in items:
            ctx = dict(item["context"])
            ctx["history"] = item.get("history") or []
            guard = IdGuard.from_context(ctx)
            label = item.get("label") or {}
            calls = label.get("tool_calls") or []
            results = label.get("tool_results") or [{}] * len(calls)
            for call, result in zip(calls, results):
                error = guard.check(call.get("arguments") or {})
                if error:
                    target = missing if "not in any earlier" in error else wrong_kind
                    target.append((item["id"], call["name"], error))
                guard.add_value(result)

        # The reference agent reports exactly one gold id outside its seed
        # (train_1696's chat_id); no gold id is of the wrong kind.
        self.assertEqual([entry[0] for entry in missing], ["train_1696"])
        self.assertEqual(wrong_kind, [])

    def test_drop_args_never_targets_a_required_parameter(self) -> None:
        train_catalog = json.loads((DATASET / "train/train_tools_catalog.json").read_text(encoding="utf-8"))
        for app in train_catalog["apps"]:
            for spec in app["tools"]:
                required = set((spec.get("parameters") or {}).get("required") or [])
                self.assertEqual(
                    DROP_ARGS.get(spec["name"], frozenset()) & required,
                    set(),
                    f"{spec['name']} drops a required parameter",
                )


class TestAgentLoop(unittest.TestCase):
    def test_multi_call_turn_and_drop_args(self) -> None:
        alarm = tool("alarm.list")
        weather = tool(
            "weather.get_forecast",
            {"date": {"type": "string"}, "location": {"type": "string"}},
            ["date"],
        )
        spec = catalog(alarm, weather)
        ctx = context(["alarm.list", "weather.get_forecast"])
        env = FakeEnv(
            allowed={"alarm.list", "weather.get_forecast"},
            required={"weather.get_forecast": {"date"}},
            results={"alarm.list": {"ok": True, "alarms": []}},
        )
        raw = (
            xml_call("alarm.list")
            + "\n"
            + xml_call(
                "weather.get_forecast",
                "<parameter=date>\n2026-11-03\n</parameter>\n"
                "<parameter=location>\nĐà Nẵng\n</parameter>\n",
            )
        )
        turns = iter([raw, "Xong."])
        seen: list[list[dict]] = []

        def generator(messages: list[dict]) -> str:
            seen.append(list(messages))
            return next(turns)

        agent = QwenAgent(
            model_path="",
            generator=generator,
            catalog=spec,
            use_native_tool_calling=True,
            max_turns=8,
        )

        calls, state = agent.run("xem báo thức và thời tiết", ctx, env)

        # Native Qwen3.5 must see the raw tool result, not the ExecutionResult
        # wrapper (training used tool_text(result)).
        tool_messages = [message for message in seen[1] if message["role"] == "tool"]
        self.assertEqual(
            [json.loads(message["content"]) for message in tool_messages],
            [{"ok": True, "alarms": []}, {"ok": True}],
        )
        self.assertEqual(state, "hash-2")
        self.assertEqual(
            env.calls,
            [
                {"name": "alarm.list", "arguments": {}},
                {"name": "weather.get_forecast", "arguments": {"date": "2026-11-03"}},
            ],
        )
        self.assertEqual(calls, env.calls)

    def test_repeated_call_is_cached(self) -> None:
        alarm = tool("alarm.list")
        spec = catalog(alarm)
        ctx = context(["alarm.list"])
        env = FakeEnv(allowed={"alarm.list"}, results={"alarm.list": {"ok": True, "alarms": []}})
        raw = xml_call("alarm.list")
        seen: list[list[dict]] = []

        def generator(messages: list[dict]) -> str:
            seen.append(list(messages))
            return raw if len(seen) == 1 else raw

        agent = QwenAgent(
            model_path="",
            generator=generator,
            catalog=spec,
            use_native_tool_calling=True,
            max_turns=8,
        )

        agent.run("xem báo thức", ctx, env)

        self.assertEqual(len(env.calls), 1)
        self.assertEqual(len(seen), 2)

    def test_time_budget_stops_before_generation(self) -> None:
        alarm = tool("alarm.list")
        spec = catalog(alarm)
        ctx = context(["alarm.list"])
        env = FakeEnv(allowed={"alarm.list"})
        generated: list[int] = []

        def generator(messages: list[dict]) -> str:
            generated.append(1)
            return "Xong."

        agent = QwenAgent(
            model_path="",
            generator=generator,
            catalog=spec,
            use_native_tool_calling=True,
            max_turns=8,
            max_seconds=1e-12,
        )

        calls, state = agent.run("xem báo thức", ctx, env)

        self.assertEqual(generated, [])
        self.assertEqual(env.calls, [])
        self.assertEqual(calls, [])
        self.assertEqual(state, "hash-0")

    def test_invented_id_is_feedback_not_a_call(self) -> None:
        sms = tool(
            "sms.send",
            {"contact_id": {"type": "string"}, "content": {"type": "string"}},
            ["contact_id", "content"],
        )
        spec = catalog(sms)
        ctx = context(["sms.send"])
        ctx["history"] = [
            {
                "role": "assistant",
                "tool_calls": [],
                "tool_results": [{"ok": True, "contacts": [{"id": "c_08"}]}],
            }
        ]
        env = FakeEnv(allowed={"sms.send"}, required={"sms.send": {"contact_id", "content"}})
        raw = xml_call(
            "sms.send",
            "<parameter=contact_id>\nc_99\n</parameter>\n"
            "<parameter=content>\nhi\n</parameter>\n",
        )
        seen: list[list[dict]] = []

        def generator(messages: list[dict]) -> str:
            seen.append(list(messages))
            return raw if len(seen) == 1 else "Xong."

        agent = QwenAgent(
            model_path="",
            generator=generator,
            catalog=spec,
            use_native_tool_calling=True,
            max_turns=8,
        )

        agent.run("nhắn cho người đó", ctx, env)

        self.assertEqual(env.calls, [])
        self.assertEqual(len(seen), 2)
        feedback = json.dumps(seen[1], ensure_ascii=False)
        self.assertIn("not in any earlier result", feedback)
        self.assertIn("not executed", feedback)
        # The rejected-call payload is the raw {"ok": false, "error": ...}
        # shape, not the ExecutionResult wrapper.
        self.assertNotIn('"executed"', feedback)
        self.assertNotIn('"validation_error"', feedback)


class TestFileASRHistoryFallback(unittest.TestCase):
    def test_missing_history_clip_does_not_reuse_final_text(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "transcribe.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "id": "x",
                        "clips": ["audio/x/x.wav", "audio/x/x_u1.wav"],
                        "text": ["final request", "first history turn"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            asr = FileASR(str(path))

            self.assertEqual(asr.transcribe("audio/x/x.wav", sample_id="x"), "final request")
            self.assertEqual(
                asr.transcribe("audio/x/x_u1.wav", sample_id="x"),
                "first history turn",
            )
            # A missing history clip must not fall back to the final request.
            with self.assertRaises(FileNotFoundError):
                asr.transcribe("audio/x/x_u2.wav", sample_id="x")


class FakeASR:
    def __init__(self, texts: dict[str, str], fail: set[str] | None = None) -> None:
        self.texts = texts
        self.fail = fail or set()
        self.calls: list[tuple[str, str | None]] = []

    def transcribe(self, audio_path: str, sample_id: str | None = None) -> str:
        self.calls.append((audio_path, sample_id))
        name = Path(audio_path).name
        if name in self.fail:
            raise RuntimeError(f"cannot read {name}")
        return self.texts.get(name, "")


class RecordingAgent:
    def __init__(self) -> None:
        self.contexts: list[dict] = []

    def run(self, transcript: str, context: dict, env: FakeEnv):
        self.contexts.append(context)
        return env.get_tool_calls(), env.get_state_hash()


class TestHistoryTranscription(unittest.TestCase):
    def _sample(self) -> dict:
        return {
            "id": "x",
            "audio": "audio/x/x.wav",
            "context": context(["alarm.list"]),
            "history": [
                {"role": "user", "audio": "audio/x/x_u1.wav"},
                {
                    "role": "assistant",
                    "text": "Đã xong.",
                    "tool_calls": [{"name": "alarm.list", "arguments": {}}],
                    "tool_results": [{"ok": True, "alarms": []}],
                },
                {"role": "user", "audio": "audio/x/x_u2.wav", "audio_text": "đã có lời"},
            ],
        }

    def test_audio_only_history_is_transcribed_without_mutating_input(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clip = root / "audio/x/x.wav"
            clip.parent.mkdir(parents=True)
            clip.write_bytes(b"")
            history_clip = root / "audio/x/x_u1.wav"
            history_clip.write_bytes(b"")

            sample = self._sample()
            asr = FakeASR({"x.wav": "yêu cầu cuối", "x_u1.wav": "lời thoại trước"})
            agent = RecordingAgent()
            pipeline = LifeMatePipeline(asr=asr, agent=agent)

            result = pipeline.run(sample, clip, FakeEnv())

            self.assertEqual(result.transcript, "yêu cầu cuối")
            self.assertEqual(
                [Path(path).name for path, _ in asr.calls],
                ["x.wav", "x_u1.wav"],
            )
            self.assertEqual(asr.calls[0][1], "x")
            self.assertEqual(asr.calls[1][1], "x")
            self.assertEqual(agent.contexts[0]["history"][0]["audio_text"], "lời thoại trước")
            self.assertEqual(agent.contexts[0]["history"][2]["audio_text"], "đã có lời")
            # The input sample is copied, not mutated.
            self.assertNotIn("audio_text", sample["history"][0])

    def test_missing_history_clip_warns_and_keeps_the_sample(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clip = root / "audio/x/x.wav"
            clip.parent.mkdir(parents=True)
            clip.write_bytes(b"")

            sample = self._sample()
            asr = FakeASR({"x.wav": "yêu cầu cuối"}, fail={"x_u1.wav"})
            agent = RecordingAgent()
            pipeline = LifeMatePipeline(asr=asr, agent=agent)

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = pipeline.run(sample, clip, FakeEnv())

            self.assertEqual(result.transcript, "yêu cầu cuối")
            self.assertTrue(any(issubclass(item.category, RuntimeWarning) for item in caught))
            self.assertNotIn("audio_text", agent.contexts[0]["history"][0])


class TestFileASRLookupPrecedence(unittest.TestCase):
    def test_sample_id_beats_colliding_basename(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "transcribe.jsonl"
            path.write_text(
                json.dumps({"id": "a", "clips": ["audio/z/b.wav"], "text": ["wrong"]})
                + "\n"
                + json.dumps(
                    {"id": "b", "clips": ["audio/b/b.wav"], "text": ["right"]}
                )
                + "\n",
                encoding="utf-8",
            )
            asr = FileASR(str(path))

            # ``b.wav`` was first indexed from sample "a"; the explicit
            # sample_id must still resolve to sample "b".
            self.assertEqual(
                asr.transcribe("audio/x/b.wav", sample_id="b"),
                "right",
            )
            # Without sample_id the basename lookup is the only option.
            self.assertEqual(asr.transcribe("audio/x/b.wav"), "wrong")


class TestFileASRMissReporting(unittest.TestCase):
    class _Fallback:
        def transcribe(self, audio_path: str, sample_id: str | None = None) -> str:
            return "fallback"

    def test_fallback_warns_once_and_counts_misses(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "transcribe.jsonl"
            path.write_text(
                json.dumps({"id": "a", "clips": ["audio/a/a.wav"], "text": ["x"]})
                + "\n",
                encoding="utf-8",
            )
            asr = FileASR(str(path), fallback=self._Fallback())

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertEqual(asr.transcribe("nope1.wav", sample_id="a"), "fallback")
                self.assertEqual(asr.transcribe("nope2.wav", sample_id="a"), "fallback")

            runtime_warnings = [
                item for item in caught if issubclass(item.category, RuntimeWarning)
            ]
            self.assertEqual(len(runtime_warnings), 1)
            self.assertEqual(asr.missing_count, 2)


class TestConfigPrecedence(unittest.TestCase):
    def _config(self, llm_turns: int, runtime_turns: int | None) -> AppConfig:
        return AppConfig(
            asr=ASRConfig(),
            llm=LLMConfig(max_turns=llm_turns),
            validator=ValidatorConfig(),
            runtime=RuntimeConfig(max_turns=runtime_turns),
        )

    def test_runtime_max_turns_overrides_llm(self) -> None:
        self.assertEqual(self._config(llm_turns=6, runtime_turns=None).max_turns, 6)
        self.assertEqual(self._config(llm_turns=6, runtime_turns=4).max_turns, 4)

    def test_file_alias_requires_transcribe_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "for_alias.yaml"
            path.write_text("asr:\n  name: file_asr\n", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(path)


class TestNativePromptParity(unittest.TestCase):
    @unittest.skipUnless(HAVE_NUM2WORDS, "requires the training environment")
    def test_prompt_messages_and_tools_match_training_formatter(self) -> None:
        from train.qwen35_format import (  # noqa: E402
            first_messages as train_first_messages,
            installed_tools as train_installed_tools,
            system_prompt as train_system_prompt,
            tool_schemas as train_tool_schemas,
            user_texts as train_user_texts,
        )

        train_catalog = json.loads(
            (DATASET / "train/train_tools_catalog.json").read_text(encoding="utf-8")
        )
        with (DATASET / "train/train.jsonl").open(encoding="utf-8") as handle:
            items = {
                item["id"]: item
                for item in (json.loads(line) for line in handle)
                if item["id"] in {"train_0001", "train_0008"}
            }

        for sample_id, item in items.items():
            with self.subTest(sample=sample_id):
                texts = train_user_texts(item)
                ctx = dict(item["context"])
                history = []
                iterator = iter(texts[1:])
                for turn in item.get("history") or []:
                    copied = dict(turn)
                    if copied.get("role") == "user":
                        copied["audio_text"] = next(iterator, "")
                    history.append(copied)
                ctx["history"] = history

                expected = train_first_messages(item, texts, train_catalog)
                actual = build_native_messages(texts[0], ctx, train_catalog)
                self.assertEqual(actual, expected)

                self.assertEqual(
                    build_native_system_prompt(ctx, train_catalog),
                    train_system_prompt(item["context"], train_catalog["apps"]),
                )
                self.assertEqual(
                    native_tool_schemas(ctx, train_catalog),
                    list(
                        train_tool_schemas(
                            train_installed_tools(ctx), train_catalog
                        ).values()
                    ),
                )


if __name__ == "__main__":
    unittest.main()

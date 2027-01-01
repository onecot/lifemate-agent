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
DATASET = next(
    (p for p in (TANLM / "Dataset", TANLM.parent / "Dataset") if p.exists()),
    TANLM / "Dataset",
)
HAVE_TRAIN_DATASET = (
    (DATASET / "train/train_tools_catalog.json").is_file()
    and (DATASET / "train/train.jsonl").is_file()
)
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
from src.factory import build_agent  # noqa: E402
from src.llm.prompt import (  # noqa: E402
    build_native_messages,
    build_native_system_prompt,
    native_tool_schemas,
)
from src.llm.qwen_agent import QwenAgent, parse_turn  # noqa: E402
from src.llm.vllm_agent import VLLMAgent  # noqa: E402
from src.pipeline import LifeMatePipeline  # noqa: E402
from src.validator.grounding import ground_arguments  # noqa: E402
from src.validator.guards import (  # noqa: E402
    DROP_ARGS,
    IdGuard,
    PARAM_ALIASES,
    argument_mentioned,
    drop_optional_arguments,
    optional_arguments_dropped,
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
    kind: str = "read",
) -> dict:
    return {
        "name": name,
        "kind": kind,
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


class TestMentionAliases(unittest.TestCase):
    def test_catalog_aliases_fold_accents_and_match_phrases(self) -> None:
        cases = {
            ("vehicle", "car4"): ["bốn chỗ", "4 chỗ", "ô tô bốn chỗ", "xe bốn chỗ"],
            ("vehicle", "car7"): ["bảy chỗ", "7 chỗ", "ô tô bảy chỗ", "xe bảy chỗ"],
            ("vehicle", "bike"): ["xe máy", "xe ôm"],
            ("type", "tuition"): ["học phí", "tiền học"],
            ("type", "tv"): ["truyền hình", "ti vi", "tv"],
        }
        for (key, value), phrases in cases.items():
            for phrase in phrases:
                with self.subTest(value=value, phrase=phrase):
                    self.assertTrue(argument_mentioned(key, value, f"Tôi cần {phrase} nhé"))

    def test_drop_policy_keeps_canonical_only_for_matching_mention(self) -> None:
        cases = [
            ("ride_hailing.get_quotes", "vehicle", "car4", "xe bốn chỗ"),
            ("bill_payment.list_bills", "type", "tuition", "học phí"),
            ("bill_payment.list_bills", "type", "tv", "truyền hình"),
        ]
        for tool_name, key, value, phrase in cases:
            with self.subTest(value=value, phrase=phrase):
                args = {key: value}
                self.assertEqual(drop_optional_arguments(tool_name, args, utterance=phrase), args)
                self.assertEqual(drop_optional_arguments(tool_name, args, utterance="xin chào"), {})

    def test_wallet_aliases_keep_but_do_not_normalize_argument(self) -> None:
        for phrase in ("momo", "zalopay", "vnpay", "ví điện tử"):
            with self.subTest(phrase=phrase):
                args = {"payment": "ewallet"}
                self.assertEqual(drop_optional_arguments("ride_hailing.book", args, utterance=f"trả qua {phrase}"), args)
        self.assertEqual(drop_optional_arguments("ride_hailing.book", {"payment": "momo"}, utterance="momo"), {"payment": "momo"})
        self.assertFalse(argument_mentioned("payment", "momo", "ví điện tử"))

    def test_ambiguous_machine_and_non_catalog_apartment_fee(self) -> None:
        self.assertEqual(drop_optional_arguments("ride_hailing.get_quotes", {"vehicle": "bike"}, utterance="máy"), {})
        self.assertNotIn("apartment_fee", repr(DROP_ARGS))
        self.assertNotIn(("apartment_fee", "apartment_fee"), PARAM_ALIASES)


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
    def test_unconditional_drop_policy_is_selectable(self) -> None:
        kwargs = {
            "utterance": "xe bốn chỗ",
            "preserve_when_mentioned": False,
        }
        self.assertEqual(
            drop_optional_arguments(
                "ride_hailing.get_quotes", {"vehicle": "car4"}, **kwargs
            ),
            {},
        )
        self.assertEqual(
            drop_optional_arguments(
                "ride_hailing.get_quotes",
                {"vehicle": "car4"},
                utterance="xe bốn chỗ",
            ),
            {"vehicle": "car4"},
        )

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

    def test_drop_args_keeps_values_the_user_said(self) -> None:
        cases = [
            (
                "ride_hailing.book",
                {"payment": "ewallet", "pickup": "nhà"},
                "gọi xe bốn chỗ về nhà, cũng trả ví nhé",
                {"payment": "ewallet", "pickup": "nhà"},
            ),
            (
                "flights.book",
                {"seat_class": "business", "flight_id": "fl_05"},
                "lấy thương gia đi",
                {"seat_class": "business", "flight_id": "fl_05"},
            ),
            (
                "tasks.add",
                {"priority": "high", "title": "Coi đá banh"},
                "ưu tiên giống cái mua quà",
                {"priority": "high", "title": "Coi đá banh"},
            ),
            (
                "food_delivery.place_order",
                {"payment": "ewallet", "restaurant_id": "rest_1"},
                "trả bằng ví nha",
                {"payment": "ewallet", "restaurant_id": "rest_1"},
            ),
        ]
        for tool_name, arguments, utterance, expected in cases:
            with self.subTest(tool_name=tool_name):
                self.assertEqual(
                    drop_optional_arguments(
                        tool_name,
                        arguments,
                        None,
                        utterance=utterance,
                    ),
                    expected,
                )

    def test_drop_args_still_drops_unmentioned_values(self) -> None:
        arguments = {"date": "2026-11-03", "location": "Hà Nội"}
        self.assertEqual(
            drop_optional_arguments(
                "weather.get_forecast",
                arguments,
                None,
                utterance="xem thời tiết ngày mai",
            ),
            {"date": "2026-11-03"},
        )
        self.assertEqual(
            optional_arguments_dropped(
                "weather.get_forecast",
                arguments,
                None,
                utterance="xem thời tiết ngày mai",
            ),
            {"location": "Hà Nội"},
        )

    def test_drop_args_keeps_profile_values(self) -> None:
        ctx = {
            "user_profile": {
                "home_address": "1 Nguyễn Văn Linh, Đà Nẵng",
            }
        }
        self.assertEqual(
            drop_optional_arguments(
                "food_delivery.place_order",
                {"address": "1 Nguyễn Văn Linh, Đà Nẵng"},
                None,
                utterance="giao đồ ăn",
                context=ctx,
            ),
            {"address": "1 Nguyễn Văn Linh, Đà Nẵng"},
        )

    def test_drop_args_keeps_a_mentioned_date_range(self) -> None:
        ctx = {"current_time": "2026-11-02T08:00:00+07:00"}
        this_week = {"date_from": "2026-11-02", "date_to": "2026-11-08"}
        self.assertEqual(
            drop_optional_arguments(
                "calendar.list_events",
                this_week,
                None,
                utterance="xem lịch tuần này",
                context=ctx,
            ),
            this_week,
        )
        # A range for a different week was not the one the user mentioned.
        self.assertEqual(
            drop_optional_arguments(
                "calendar.list_events",
                {"date_from": "2026-12-02", "date_to": "2026-12-08"},
                None,
                utterance="xem lịch tuần này",
                context=ctx,
            ),
            {},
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
    @unittest.skipUnless(HAVE_TRAIN_DATASET, "requires local competition Dataset/")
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

    @unittest.skipUnless(HAVE_TRAIN_DATASET, "requires local competition Dataset/")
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
                "<parameter=location>\nHà Nội\n</parameter>\n",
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
        self.assertEqual(agent.last_trace["turns"], 2)
        self.assertEqual(agent.last_trace["stop_reason"], "final")
        self.assertEqual(
            [entry["key"] for entry in agent.last_trace["dropped_arguments"]],
            ["location"],
        )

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
        self.assertEqual(agent.last_trace["stop_reason"], "final")
        self.assertEqual(agent.last_trace["turns"], 2)
        self.assertEqual(len(agent.last_trace["rejected_calls"]), 1)
        self.assertEqual(
            agent.last_trace["rejected_calls"][0]["stage"], "id_guard"
        )


class TestWriteCache(unittest.TestCase):
    def _make_agent(self, turns: list[str], spec: dict) -> QwenAgent:
        iterator = iter(turns)
        return QwenAgent(
            model_path="",
            generator=lambda messages: next(iterator),
            catalog=spec,
            use_native_tool_calling=True,
            max_turns=8,
        )

    def test_write_repeats_in_a_later_turn(self) -> None:
        redeem = tool(
            "loyalty.redeem",
            {"program": {"type": "string"}},
            ["program"],
            kind="write",
        )
        spec = catalog(redeem)
        ctx = context(["loyalty.redeem"])
        env = FakeEnv(
            allowed={"loyalty.redeem"},
            required={"loyalty.redeem": {"program"}},
        )
        raw = xml_call(
            "loyalty.redeem",
            "<parameter=program>\nprog_815\n</parameter>\n",
        )
        agent = self._make_agent([raw, raw, "Xong."], spec)

        calls, _ = agent.run("đổi điểm hai lần", ctx, env)

        # The gold data contains intentional duplicate writes in separate
        # turns; the cache must not swallow the second redemption.
        self.assertEqual(len(env.calls), 2)
        self.assertEqual(len(calls), 2)
        self.assertEqual(agent.last_trace["cache_hits"], 0)
        self.assertEqual(agent.last_trace["stop_reason"], "final")

    def test_write_duplicate_in_the_same_turn_is_deduped(self) -> None:
        redeem = tool(
            "loyalty.redeem",
            {"program": {"type": "string"}},
            ["program"],
            kind="write",
        )
        spec = catalog(redeem)
        ctx = context(["loyalty.redeem"])
        env = FakeEnv(
            allowed={"loyalty.redeem"},
            required={"loyalty.redeem": {"program"}},
        )
        raw = (
            xml_call(
                "loyalty.redeem",
                "<parameter=program>\nprog_815\n</parameter>\n",
            )
            + "\n"
            + xml_call(
                "loyalty.redeem",
                "<parameter=program>\nprog_815\n</parameter>\n",
            )
        )
        agent = self._make_agent([raw, "Xong."], spec)

        agent.run("đổi điểm", ctx, env)

        self.assertEqual(len(env.calls), 1)
        self.assertEqual(agent.last_trace["cache_hits"], 1)


class _FakeTokenizer:
    """Tiny deterministic tokenizer for the context-fitting unit test."""

    def apply_chat_template(
        self,
        messages: list[dict],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: object,
    ) -> str:
        return "\n".join(json.dumps(message, ensure_ascii=False) for message in messages)

    def __call__(self, text: str) -> dict:
        return {"input_ids": list(range(len(text.split())))}

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(item) for item in ids)


class TestContextGuard(unittest.TestCase):
    def test_oldest_history_is_trimmed_before_the_final_request(self) -> None:
        agent = QwenAgent(
            model_path="",
            generator=lambda messages: "Xong.",
            max_context_tokens=16_384,
            max_new_tokens=10,
        )
        agent._tokenizer = _FakeTokenizer()
        messages: list[dict] = [{"role": "system", "content": "system rules"}]
        for index in range(4):
            messages.append(
                {
                    "role": "user",
                    "content": f"history user {index} " + "x " * 30,
                }
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "test.read",
                                "arguments": {"index": index},
                            },
                        }
                    ],
                }
            )
            messages.append(
                {"role": "tool", "content": json.dumps({"ok": True, "id": index})}
            )
        messages.append(
            {"role": "user", "content": "FINAL_REQUEST_MARKER " + "y " * 10}
        )
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": "test.read", "arguments": {}},
                    }
                ],
            }
        )
        messages.append({"role": "tool", "content": json.dumps({"ok": True})})

        initial = agent._count_prompt_tokens(agent._render_prompt(messages, None))
        # Make the budget 10 tokens smaller than the initial prompt so at
        # least one (but not all) history turn has to go.
        agent.max_context_tokens = (
            initial - 10 + agent.max_new_tokens + 64
        )

        fitted, _, stats = agent._fit_context(messages, None)

        self.assertTrue(stats["context_trimmed"])
        self.assertGreaterEqual(stats["trimmed_history_turns"], 1)
        self.assertEqual(fitted[0]["role"], "system")
        joined = "\n".join(
            str(message.get("content") or "") for message in fitted
        )
        self.assertIn("FINAL_REQUEST_MARKER", joined)
        history_users = [
            message
            for message in fitted
            if message["role"] == "user"
            and str(message.get("content") or "").startswith("history user")
        ]
        self.assertLess(len(history_users), 4)


class TestVLLMAgent(unittest.TestCase):
    def test_v4_config_builds_vllm_agent(self) -> None:
        config = load_config(TANLM / "configs" / "exp_v4_vllm.yaml")
        agent = build_agent(config, catalog=None, dry_run=False)
        self.assertIsInstance(agent, VLLMAgent)
        self.assertEqual(agent.speculative_method, "mtp")
        self.assertEqual(agent.num_speculative_tokens, 2)
        self.assertTrue(agent.enable_prefix_caching)
        self.assertEqual(agent.gpu_memory_utilization, 0.45)
        self.assertIsNone(agent._llm)  # construction must not load vLLM

    def test_mtp2_speculative_config(self) -> None:
        agent = VLLMAgent(
            model_path="",
            generator=lambda messages: "Xong.",
            speculative_method="mtp",
            num_speculative_tokens=2,
        )
        self.assertEqual(
            agent._speculative_config(),
            {"method": "mtp", "num_speculative_tokens": 2},
        )
        disabled = VLLMAgent(
            model_path="",
            generator=lambda messages: "Xong.",
            speculative_method="none",
        )
        self.assertIsNone(disabled._speculative_config())

    def test_shared_react_loop_with_generator(self) -> None:
        alarm = tool("alarm.list")
        spec = catalog(alarm)
        ctx = context(["alarm.list"])
        env = FakeEnv(allowed={"alarm.list"})
        turns = iter([xml_call("alarm.list"), "Xong."])
        agent = VLLMAgent(
            model_path="",
            generator=lambda messages: next(turns),
            catalog=spec,
            use_native_tool_calling=True,
            max_turns=8,
        )

        calls, _ = agent.run("xem báo thức", ctx, env)

        self.assertEqual(len(env.calls), 1)
        self.assertEqual(calls, env.calls)
        self.assertEqual(agent.last_trace["turns"], 2)
        self.assertEqual(agent.last_trace["stop_reason"], "final")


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
    @unittest.skipUnless(HAVE_TRAIN_DATASET, "requires local competition Dataset/")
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

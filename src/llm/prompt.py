"""Prompt templates shared by Qwen-style agents.

The system prompt contains the tool catalog filtered by the sample's installed
apps.  The user prompt contains the ASR transcript, current time, location and
user profile.  Keeping prompt construction here makes it easy to swap the LLM
without touching the pipeline.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Mapping, Sequence

from ..utils.context import installed_tool_names, user_profile
from ..validator.grounding import catalog_map

__all__ = [
    "NATIVE_RULES",
    "SYSTEM_PROMPT",
    "WEEKDAY",
    "build_messages",
    "build_native_messages",
    "build_native_system_prompt",
    "build_system_prompt",
    "build_user_prompt",
    "native_tool_schemas",
    "render_tools",
]

SYSTEM_PROMPT = """Bạn là LifeMate, trợ lý thực thi tác vụ trên điện thoại của người dùng Việt Nam.

Nhiệm vụ: đọc câu nói (transcript), context của mẫu và danh sách tool, sau đó gọi các tool cần thiết để hoàn thành yêu cầu.

Quy tắc:
1. Mỗi lượt chỉ trả về DUY NHẤT một JSON object, không thêm chữ giải thích.
2. Muốn gọi tool:
   {"tool": "<tên tool>", "arguments": {...}}
3. Muốn kết thúc:
   {"final": "<câu trả lời ngắn gọn>"}
4. Chỉ gọi tool có trong danh sách được cài. Không bịa tên tool.
5. Không bịa ID, địa chỉ, số điện thoại hay thời gian. Chỉ dùng giá trị có trong context hoặc trong kết quả tool.
6. Với địa chỉ, có thể dùng "nhà", "công ty", "thành phố"; lớp validator sẽ map sang hồ sơ người dùng.
7. Nếu tool trả về lỗi hoặc không tìm thấy dữ liệu, hãy thử cách khác hoặc kết thúc bằng {"final": ...}.
8. Không đọc trực tiếp file state; mọi dữ liệu phải lấy qua tool.
9. Không gọi lại cùng một tool với đúng bộ tham số đã gọi thành công.
10. Nếu thiếu tham số bắt buộc (điểm đến, thời gian, người nhận, ...), gọi
    {"tool": "sys.ask_missing_info", "arguments": {"tool_name": "<tool>", "params": ["<tham số>"]}}
    thay vì bịa giá trị.

Ví dụ:
{"tool": "smart_home.get_status", "arguments": {}}
{"tool": "smart_home.light_set", "arguments": {"device_id": "light_kitchen", "power": "on"}}
{"tool": "sys.ask_missing_info", "arguments": {"tool_name": "ride_hailing.book", "params": ["dropoff"]}}
{"final": "Đã bật đèn phòng khách."}
"""


def render_tools(
    context: Mapping[str, Any] | None,
    catalog: Mapping[str, Any] | None,
) -> str:
    """Render the installed tools and their parameter schemas."""

    installed = installed_tool_names(context)
    # The meta tool is always available, even though it is not listed in
    # ``installed_apps`` by the dataset.
    installed.add("sys.ask_missing_info")
    specs = catalog_map(catalog)
    lines: list[str] = []

    for name in sorted(installed):
        spec = specs.get(name)
        if not spec:
            lines.append(f"- {name}")
            continue
        description = str(spec.get("description") or "").strip()
        parameters = spec.get("parameters") or {}
        parameter_text = json.dumps(parameters, ensure_ascii=False)
        lines.append(f"- {name}: {description} | parameters={parameter_text}")

    if not lines:
        lines.append("(không có tool nào được cài cho mẫu này)")
    return "\n".join(lines)


def build_system_prompt(
    context: Mapping[str, Any] | None,
    catalog: Mapping[str, Any] | None = None,
) -> str:
    """Build the system message with the sample-specific tool list."""

    return (
        SYSTEM_PROMPT
        + "\nDANH SÁCH TOOL ĐƯỢC CÀI CHO MẪU NÀY:\n"
        + render_tools(context, catalog)
    )


def build_user_prompt(transcript: str, context: Mapping[str, Any] | None) -> str:
    """Build the user message from ASR output and sample context."""

    context = context or {}
    profile = user_profile(context)
    location = context.get("location")
    lines = [
        "Transcript từ ASR:",
        transcript.strip() or "(rỗng)",
        "",
        f"Thời gian hiện tại: {context.get('current_time', 'không rõ')}",
        f"Múi giờ: {context.get('timezone', 'không rõ')}",
        f"Vị trí: {json.dumps(location, ensure_ascii=False) if location else 'không rõ'}",
        "Hồ sơ người dùng:",
        json.dumps(profile, ensure_ascii=False, indent=2),
    ]

    history = context.get("history")
    if history:
        lines.extend(
            [
                "",
                "Lịch sử hội thoại:",
                json.dumps(history, ensure_ascii=False, indent=2),
            ]
        )
    return "\n".join(lines)


def build_messages(
    transcript: str,
    context: Mapping[str, Any] | None,
    catalog: Mapping[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Return chat messages ready for ``tokenizer.apply_chat_template``."""

    return [
        {"role": "system", "content": build_system_prompt(context, catalog)},
        {"role": "user", "content": build_user_prompt(transcript, context)},
    ]


# =============================================================================
# Native Qwen3.5 tool-calling format
# =============================================================================
# This block must stay byte-for-byte in sync with ``train/qwen35_format.py``:
# the SFT checkpoint was trained with that exact system prompt, tool schema
# ordering and message sequence.  The agent passes the schemas to the tokenizer
# chat template, so calls are emitted as native XML:
#
#   <tool_call>
#   <function=calendar.list_events>
#   </function>
#   </tool_call>
#
# ``tests/test_agent_v3.py`` compares this prompt with the training formatter.

WEEKDAY = [
    "Thứ Hai",
    "Thứ Ba",
    "Thứ Tư",
    "Thứ Năm",
    "Thứ Sáu",
    "Thứ Bảy",
    "Chủ Nhật",
]

NATIVE_RULES = """You are LifeMate, a Vietnamese voice assistant on the user's phone. You carry out the user's request by calling the tools of the apps installed on the device.

# Input
- The user's words come from speech recognition: lowercase, no punctuation, numbers spoken as Vietnamese words ("hai trăm năm mươi nghìn" = 250000, "sáu rưỡi" = 6:30, "bốn chỗ" = 4), and some words may be misrecognised. Read for the intended meaning and match names loosely.
- Earlier turns are shown with the tool calls the assistant already made and their results. Those actions are already done: never repeat them. Reuse ids found in earlier results instead of looking them up again.
- Only the user's LAST message is your task; earlier messages are context.

# What to do
1. Find every action the last message asks for (there may be several) and do all of them.
2. Use only the tools you are given. If the user wants something that no given tool can do (for example the app is not installed), make no call for that part and do not substitute another app.
3. If the user cancels or corrects themselves ("thôi", "khỏi", "không cần nữa", "à không", "à mà thôi"), follow only their final intent; if they cancel everything, make no call. Chit-chat or thanks needs no call.
4. Every call is scored: a call that is not needed, or has an argument the user did not ask for, costs points. So:
   - Call a read tool only when you need it: to get an id or value that a write tool requires, to check a condition the user set ("nếu mai mưa thì ..."), or because the user asked for that information. Never read just to double-check. Book, order or pay directly when you have what the write tool needs: no price quotes, balances or statuses unless the request depends on them (a price or money condition, "nếu đủ tiền") or the user asked.
   - Call read/list tools with only their required parameters, no optional filters (no type, room, floor, date range, limit): e.g. calendar.list_events {}, smart_home.get_status {}, bill_payment.list_bills {}. Search tools take the words to search, e.g. contacts.search {"query": "Lan"}.
   - Give write tools their required parameters plus only the optional ones whose value the user actually said. Never add a label, note, description, title or other text the user did not say.
5. Ids (contact_id, device_id, event_id, beneficiary_id, ...) must come from tool results or earlier turns, never invented. Read each tool's description to see which tool provides an id. The parameter name says the kind: a beneficiary_id comes from banking.list_beneficiaries, a contact_id from contacts.search; never pass one kind of id as another.
6. After a search or list: if exactly one entry fits the user's words, use it. If several entries fit equally (e.g. two contacts named Lan and the user only said "Lan"), do not pick one: call sys.ask_missing_info for that id parameter. Search tools match part of the stored name: search with just the name or item the user said ("Minh", not "Minh đồng nghiệp"). If a search finds nothing, do not search again with other words: that entry does not exist.
7. Missing information: never invent a value the user did not give and the tools cannot provide: no made-up time or date for a reminder, alarm or event, no made-up amount, recipient, option or message. If a required parameter is missing, call sys.ask_missing_info with tool_name = that tool and params = the missing required parameter names exactly as in its schema (e.g. "nhắc tôi tưới cây" with no time: sys.ask_missing_info {"tool_name": "reminders.create", "params": ["time"]}). Still carry out the other, complete parts of the request.
8. Conditional request ("nếu A thì X", "nếu A thì X, không thì Y"): first call the read that checks A and wait for its result, then do only the branch that holds: X, or Y, or nothing. Never do both branches, never act before checking.
   Several items ("tất cả", "hết", "mấy hoá đơn đến hạn ..."): list once, keep every item that matches all the user's conditions (dates, amounts, exceptions), and call the write tool once for each of them.
9. Argument values:
   - Date-times in ISO 8601 with the +07:00 offset (2026-11-16T17:00:00+07:00), dates as YYYY-MM-DD, resolved from the current time: "hôm nay", "mai", "mốt", "tối nay", "thứ sáu này", "cuối tuần".
   - Clock words: sáng = morning, trưa = noon; chiều and tối hours 1-11 are afternoon/evening, so add 12 (chiều 3 giờ = 15:00); "rưỡi" = and a half (mười một rưỡi = 11:30); "X giờ kém Y" = Y minutes BEFORE X o'clock, so the hour is X - 1 (3 giờ kém 10 chiều = 14:50).
   - Numbers as JSON numbers of the schema's type; money in VND as plain digits ("một triệu rưỡi" = 1500000, "hai triệu tám" = 2800000).
   - Places: an address argument (pickup, dropoff, address, ...) must be a real address. "nhà" = copy the home_address text from the user profile, "công ty" / "chỗ làm" = copy the work_address text, never the word itself; a place named by an event ("chỗ họp phụ huynh") = that event's location from the calendar.
   - Free-text fields the user dictated (message content, reminder content): short Vietnamese with proper diacritics, using the user's own words, without filler like "nhé, giúp anh".
   - Enum fields: exactly one of the listed values.
10. Write tool calls directly, with no explanation before them. Calls that do not depend on each other go in the same reply (e.g. two lookups). A call that depends on a read's result (its condition, an id, an amount) must wait for that result, in a later reply.
11. When everything is done, or nothing should be done, reply with one short Vietnamese sentence and no tool call.

# Examples (call -> result)
- "nhắc chị đổ xăng lúc năm giờ chiều mai với nhắn cho lan là nhớ mang hộ cái sạc" (today 2026-11-02):
  reminders.create {"content": "đổ xăng", "time": "2026-11-03T17:00:00+07:00"}
  contacts.search {"query": "Lan"} -> two contacts named Lan
  sys.ask_missing_info {"tool_name": "sms.send", "params": ["contact_id"]}
- "cái còn lại nếu mai mưa thì dời muộn nửa tiếng không mưa giữ nguyên" (the remaining alarm is known from an earlier turn):
  weather.get_forecast {"date": "2026-11-14"} -> rain: false
  no rain, so nothing else to do.
- "điện tháng này tăng quá cứ vượt ba trăm số thì báo chị à không ba trăm rưỡi đi":
  home_energy.set_alert {"threshold_kwh": 350}
- "nếu ví đủ tiền thì trả hoá đơn điện bằng ví không thì trả bằng ngân hàng":
  ewallet.get_balance {} -> balance 120000
  bill_payment.list_bills {} -> electricity bill_02, amount 450000
  bill_payment.pay {"bill_id": "bill_02", "source": "bank"}   (not enough in the wallet, so only the bank branch)
- "đặt giúp tôi hai vé tàu đi hải phòng chuyến sáng mai" when no app on the device sells train tickets: no call."""


def _iter_catalog_tools(catalog: Mapping[str, Any] | None):
    """Yield tool specs in catalog order (apps list or flattened mapping)."""

    if not catalog:
        return
    apps = catalog.get("apps")
    if isinstance(apps, list):
        for app in apps:
            if not isinstance(app, Mapping):
                continue
            for tool in app.get("tools") or []:
                if isinstance(tool, Mapping):
                    yield tool
        return
    for name, spec in sorted(catalog.items()):
        if isinstance(spec, Mapping):
            tool = dict(spec)
            tool.setdefault("name", name)
            yield tool


def native_tool_schemas(
    context: Mapping[str, Any] | None,
    catalog: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Return the sample's callable tools as chat-template functions.

    The order and descriptions match ``train/qwen35_format.py::tool_schemas``:
    catalog order, ``returns`` appended to the description, and the meta tool
    ``sys.ask_missing_info`` always available.
    """

    installed = installed_tool_names(context)
    installed.add("sys.ask_missing_info")

    schemas: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tool in _iter_catalog_tools(catalog):
        name = tool.get("name")
        if not isinstance(name, str) or not name or name not in installed:
            continue
        if name in seen:
            continue
        seen.add(name)
        description = str(tool.get("description") or "")
        returns = str(tool.get("returns") or "")
        if returns:
            description = f"{description} Trả về: {returns}".strip()
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": tool.get("parameters") or {},
                },
            }
        )
    return schemas


def build_native_system_prompt(
    context: Mapping[str, Any] | None,
    catalog: Mapping[str, Any] | None = None,
) -> str:
    """Build the v7-style system prompt used to train the Qwen3.5 SFT model."""

    context = context or {}
    current_time = context.get("current_time")
    try:
        now = datetime.fromisoformat(str(current_time))
        weekday = WEEKDAY[now.weekday()]
    except (TypeError, ValueError):
        weekday = ""

    installed = context.get("installed_apps") or {}
    apps = (catalog or {}).get("apps")
    if not isinstance(apps, list):
        apps = []

    lines = [
        NATIVE_RULES,
        "",
        "# Context",
        f"- Current time: {current_time} ({weekday}), "
        f"timezone {context.get('timezone', 'Asia/Ho_Chi_Minh')}",
        f"- User profile: {json.dumps(context.get('user_profile', {}), ensure_ascii=False)}",
        f"- Current location: {json.dumps(context.get('location', {}))}",
        "- Installed apps:",
    ]
    lines += [
        f"  - {app.get('id')} ({app.get('name_vi', '')}): {app.get('description', '')}"
        for app in apps
        if app.get("id") in installed
    ]
    return "\n".join(lines)


def _as_call(name: str, arguments: Mapping[str, Any] | None) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": str(name), "arguments": dict(arguments or {})},
    }


def _tool_text(result: Any) -> str:
    return json.dumps(result, ensure_ascii=False)


def _native_history_messages(
    history: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for turn in history or []:
        if not isinstance(turn, Mapping):
            continue
        role = turn.get("role")
        if role == "user":
            text = turn.get("audio_text") or turn.get("text") or ""
            messages.append({"role": "user", "content": str(text)})
            continue
        if role != "assistant":
            continue

        calls = turn.get("tool_calls") or []
        results = turn.get("tool_results") or []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[Any] = []
        for index, call in enumerate(calls):
            if not isinstance(call, Mapping) or not call.get("name"):
                continue
            tool_calls.append(_as_call(str(call["name"]), call.get("arguments") or {}))
            tool_results.append(results[index] if index < len(results) else {})

        if tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": turn.get("text") or "",
                    "tool_calls": tool_calls,
                }
            )
            messages.extend(
                {"role": "tool", "content": _tool_text(result)}
                for result in tool_results
            )
        else:
            messages.append(
                {"role": "assistant", "content": turn.get("text") or ""}
            )
    return messages


def build_native_messages(
    transcript: str,
    context: Mapping[str, Any] | None,
    catalog: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build the exact message list used by the Qwen3.5 SFT training data.

    History user turns must already contain text; the pipeline transcribes any
    audio-only history clip before calling the agent.
    """

    context = context or {}
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": build_native_system_prompt(context, catalog),
        }
    ]
    messages.extend(_native_history_messages(context.get("history")))
    messages.append({"role": "user", "content": str(transcript).strip()})
    return messages

"""Build Qwen3.5 native-tool ReAct conversations for LifeMate SFT.

This module is intentionally self-contained so training does not import another
teammate's repository at runtime.  The format mirrors the 57.94 public pipeline:

* system prompt: task rules + sample context + installed apps;
* tools: the sample's installed tools only, in the Qwen3.5 chat-template
  ``<tools>`` format;
* history: real user turns, assistant tool calls, and their tool results;
* target: one assistant tool-call turn per gold call, each followed by its gold
  result, then a short final assistant reply.

User text is normalised exactly like the ASR output used at inference time
(``num_norm``): lowercase, digits spelled out, one tone placement.
"""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

FINAL = "Xong."

#: Held-out apps used by the team's honest dev split.  A sample is in dev when
#: any tool call (final turn or history) touches one of these apps.
DEV_APPS = {"exchange_rate", "flights", "gold_price", "lottery"}

WEEKDAY = [
    "Thứ Hai",
    "Thứ Ba",
    "Thứ Tư",
    "Thứ Năm",
    "Thứ Sáu",
    "Thứ Bảy",
    "Chủ Nhật",
]

RULES = """You are LifeMate, a Vietnamese voice assistant on the user's phone. You carry out the user's request by calling the tools of the apps installed on the device.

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


# ---------------------------------------------------------------------------
# Text normalisation: must match the ASR output the model sees at inference.
# ---------------------------------------------------------------------------
def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s.lower())
    return " ".join(re.sub(r"[^\w\s]", " ", s).split())


def num_norm(s: str) -> str:
    """Spell digits like the ASR output; keep phone numbers digit by digit."""

    from num2words import num2words

    s = unicodedata.normalize(
        "NFC",
        re.sub(
            r"(o(?=.[ae]\b)|u(?=.y\b))([\u0300\u0301\u0303\u0309\u0323])(.)",
            r"\1\3\2",
            unicodedata.normalize("NFD", s.lower()),
        ),
    )
    s = re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", s)

    def spell(d: str) -> str:
        if d[0] == "0" and len(d) > 1:  # phone number: one digit at a time
            return " ".join(num2words(int(x), lang="vi") for x in d)
        return num2words(int(d), lang="vi")

    return norm(re.sub(r"\d+", lambda m: f" {spell(m.group())} ", s))


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------
def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def dev_ids(items: Sequence[Mapping[str, Any]]) -> set[str]:
    """Sample ids whose final or history tool calls touch a held-out app."""

    ids: set[str] = set()
    for item in items:
        calls = list((item.get("label") or {}).get("tool_calls") or [])
        for turn in item.get("history") or []:
            calls.extend(turn.get("tool_calls") or [])
        apps = {str(call.get("name", "")).split(".")[0] for call in calls}
        if apps & DEV_APPS:
            ids.add(str(item["id"]))
    return ids


def installed_tools(context: Mapping[str, Any]) -> set[str]:
    names: set[str] = set()
    for app in (context.get("installed_apps") or {}).values():
        names.update(app.get("tools") or [])
    names.add("sys.ask_missing_info")
    return names


def catalog_map(catalog: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        tool["name"]: tool
        for app in catalog.get("apps", [])
        for tool in app.get("tools", [])
        if tool.get("name")
    }


def tool_schemas(
    allowed: Iterable[str], catalog: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Qwen3.5 chat-template function schemas for the sample's tools."""

    allowed = set(allowed)
    out: dict[str, dict[str, Any]] = {}
    for app in catalog.get("apps", []):
        for tool in app.get("tools", []):
            name = tool.get("name")
            if not name or name not in allowed:
                continue
            description = str(tool.get("description") or "")
            returns = str(tool.get("returns") or "")
            if returns:
                description = f"{description} Trả về: {returns}".strip()
            out[name] = {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": tool.get("parameters") or {},
                },
            }
    return out


def system_prompt(context: Mapping[str, Any], apps: Sequence[Mapping[str, Any]]) -> str:
    now = datetime.fromisoformat(str(context["current_time"]))
    installed = context.get("installed_apps") or {}
    lines = [
        RULES,
        "",
        "# Context",
        f"- Current time: {context['current_time']} ({WEEKDAY[now.weekday()]}), "
        f"timezone {context.get('timezone', 'Asia/Ho_Chi_Minh')}",
        f"- User profile: {json.dumps(context.get('user_profile', {}), ensure_ascii=False)}",
        f"- Current location: {json.dumps(context.get('location', {}))}",
        "- Installed apps:",
    ]
    lines += [
        f"  - {app['id']} ({app.get('name_vi', '')}): {app.get('description', '')}"
        for app in apps
        if app.get("id") in installed
    ]
    return "\n".join(lines)


def as_call(name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": name, "arguments": dict(arguments or {})},
    }


def tool_text(result: Any) -> str:
    return json.dumps(result, ensure_ascii=False)


def user_texts(item: Mapping[str, Any]) -> list[str]:
    """Final request first, then the earlier user turns in clip order."""

    texts = [num_norm(str(item.get("audio_text") or ""))]
    for turn in item.get("history") or []:
        if turn.get("role") == "user":
            texts.append(num_norm(str(turn.get("audio_text") or turn.get("text") or "")))
    return texts


def history_messages(
    history: Sequence[Mapping[str, Any]], texts: Sequence[str]
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    iterator = iter(texts)
    for turn in history or []:
        role = turn.get("role")
        if role == "user":
            messages.append({"role": "user", "content": next(iterator, "")})
            continue
        calls = turn.get("tool_calls") or []
        if calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": turn.get("text") or "",
                    "tool_calls": [
                        as_call(str(call["name"]), call.get("arguments") or {})
                        for call in calls
                    ],
                }
            )
            results = turn.get("tool_results") or [{}] * len(calls)
            messages.extend(
                {"role": "tool", "content": tool_text(result)} for result in results
            )
        else:
            messages.append({"role": "assistant", "content": turn.get("text") or ""})
    return messages


def first_messages(
    item: Mapping[str, Any],
    texts: Sequence[str],
    catalog: Mapping[str, Any],
) -> list[dict[str, Any]]:
    return (
        [{"role": "system", "content": system_prompt(item["context"], catalog.get("apps", []))}]
        + history_messages(item.get("history") or [], texts[1:])
        + [{"role": "user", "content": texts[0]}]
    )


def conversation(
    item: Mapping[str, Any], catalog: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], int]:
    """Return (messages, index of the first target assistant turn)."""

    texts = user_texts(item)
    messages = first_messages(item, texts, catalog)
    first = len(messages)
    label = item.get("label") or {}
    calls = label.get("tool_calls") or []
    results = label.get("tool_results") or [{}] * len(calls)
    for call, result in zip(calls, results):
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [as_call(str(call["name"]), call.get("arguments") or {})],
            }
        )
        messages.append({"role": "tool", "content": tool_text(result)})
    messages.append({"role": "assistant", "content": FINAL})
    return messages, first


def _render(tokenizer: Any, messages: Sequence[Mapping[str, Any]], tools: list[dict], generate: bool) -> str:
    kwargs = dict(tools=tools, add_generation_prompt=generate, tokenize=False)
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def encode(
    tokenizer: Any,
    item: Mapping[str, Any],
    catalog: Mapping[str, Any],
    max_seq_length: int = 16384,
) -> dict[str, Any] | None:
    """Tokenise one sample with labels only on assistant turns.

    Returns ``None`` when the conversation exceeds ``max_seq_length``.
    """

    messages, first = conversation(item, catalog)
    tools = list(tool_schemas(installed_tools(item["context"]), catalog).values())
    full = _render(tokenizer, messages, tools, generate=False)

    spans: list[tuple[int, int]] = []
    for index in range(first, len(messages)):
        if messages[index]["role"] != "assistant":
            continue
        prefix = _render(tokenizer, messages[:index], tools, generate=True)
        if not full.startswith(prefix):
            raise ValueError(f"chat-template prefix mismatch at {item['id']} turn {index}")
        end = full.index("<|im_end|>", len(prefix)) + len("<|im_end|>")
        spans.append((len(prefix), end))

    encoded = tokenizer(full, return_offsets_mapping=True)
    input_ids = list(encoded["input_ids"])
    if len(input_ids) > max_seq_length:
        return None

    offsets = encoded.get("offset_mapping")
    if offsets is None:  # slow tokenizer fallback: use prefix token lengths
        labels = [-100] * len(input_ids)
        for start, end in spans:
            start_token = len(
                tokenizer(full[:start], add_special_tokens=False)["input_ids"]
            )
            end_token = len(tokenizer(full[:end], add_special_tokens=False)["input_ids"])
            labels[start_token:end_token] = input_ids[start_token:end_token]
    else:
        labels = [
            token
            if any(start <= begin and finish <= end for start, end in spans)
            else -100
            for token, (begin, finish) in zip(input_ids, offsets)
        ]

    return {
        "id": str(item["id"]),
        "input_ids": input_ids,
        "labels": labels,
        "n_tokens": len(input_ids),
        "n_target": sum(token != -100 for token in labels),
    }

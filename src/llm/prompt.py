"""Prompt templates shared by Qwen-style agents.

The system prompt contains the tool catalog filtered by the sample's installed
apps.  The user prompt contains the ASR transcript, current time, location and
user profile.  Keeping prompt construction here makes it easy to swap the LLM
without touching the pipeline.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

from ..utils.context import installed_tool_names, user_profile
from ..validator.grounding import catalog_map

__all__ = [
    "SYSTEM_PROMPT",
    "build_messages",
    "build_system_prompt",
    "build_user_prompt",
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

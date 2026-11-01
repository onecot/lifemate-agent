"""Hard guards ported from the 57.94 public pipeline.

Two failure modes are expensive in the competition because every executed call
is scored:

* a write call carrying optional parameters the user never mentioned
  (``payment``, ``note``, ``date_from`` ...);
* a call using an invented id, or an id of the wrong kind (a contact id passed
  as ``beneficiary_id``).

:data:`DROP_ARGS` lists the optional parameters the training gold almost never
passes.  They are removed **only when the user did not mention the value** in
the utterance or user profile; an explicit "trả bằng ví" keeps ``payment`` and
"thương gia" keeps ``seat_class``.  :class:`IdGuard` checks every ``*_id``
argument against the scalars that appeared in the sample context, earlier
turns, or earlier tool results, and against the kind of list the id came from.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Mapping

__all__ = [
    "DROP_ARGS",
    "PARAM_ALIASES",
    "VALUE_ALIASES",
    "IdGuard",
    "argument_mentioned",
    "drop_optional_arguments",
    "fold",
    "list_ids",
    "optional_arguments_dropped",
    "scalars",
    "summarize_ids",
]

#: Optional arguments the gold trajectories almost never pass.  The reference
#: agent measured <= 20% usage for reads and <= 6% for writes; dropping them
#: prevents a call from being scored as unmatched.  Entries for the held-out
#: apps are included because this project evaluates on public/private, not on
#: the team's dev split.
#:
#: The list is only a candidate set: :func:`drop_optional_arguments` keeps an
#: entry when the user explicitly mentioned its value (or a known alias) in the
#: current utterance / user profile.
DROP_ARGS: dict[str, frozenset[str]] = {
    # reads
    "banking.list_transactions": frozenset({"limit"}),
    "bill_payment.list_bills": frozenset({"type"}),
    "chat_ott.read_chat": frozenset({"limit"}),
    "email.list": frozenset({"unread_only"}),
    "food_delivery.order_history": frozenset({"limit"}),
    "ride_hailing.get_quotes": frozenset({"vehicle"}),
    "ride_hailing.get_ride": frozenset({"ride_id"}),
    "sms.read_recent": frozenset({"limit"}),
    "tasks.list": frozenset({"status"}),
    "smart_home.get_status": frozenset({"floor", "type", "room"}),
    "appliances.list": frozenset({"type"}),
    "home_security.list_alerts": frozenset({"since"}),
    "weather.get_forecast": frozenset({"location"}),
    "weather.get_current": frozenset({"location"}),
    "loyalty.list_vouchers": frozenset({"merchant"}),
    "tv.guide": frozenset({"date"}),
    "calendar.list_events": frozenset({"date_from", "date_to"}),
    "reminders.list": frozenset({"date"}),
    "phone.recent_calls": frozenset({"missed_only"}),
    # writes
    "alarm.create": frozenset({"label", "repeat"}),
    "banking.transfer": frozenset({"note"}),
    "calendar.create_event": frozenset({"attendees"}),
    "calendar.update_event": frozenset({"location", "title"}),
    "email.create_draft": frozenset({"cc"}),
    "music.play": frozenset({"device"}),
    "food_delivery.place_order": frozenset({"address", "payment"}),
    "reminders.create": frozenset({"repeat"}),
    "ride_hailing.book": frozenset({"payment"}),
    "smart_home.light_set": frozenset({"color"}),
    "tasks.add": frozenset({"priority"}),
    # held-out apps in the team's dev split (public/private still use them)
    "flights.search": frozenset({"passengers"}),
    "flights.book": frozenset({"seat_class"}),
}


#: Vietnamese phrases users say for common canonical enum values.  A canonical
#: value is kept when either the literal value or one of these phrases appears
#: in the current utterance / user profile.
VALUE_ALIASES: dict[str, tuple[str, ...]] = {
    "ewallet": ("vi", "vi dien tu", "vi dien thoai", "tra bang vi", "ewallet", "momo", "zalopay", "vnpay"),
    "bank": ("ngan hang", "tai khoan", "chuyen khoan", "the ngan hang", "bank"),
    "cash": ("tien mat", "cash"),
    "business": ("thuong gia", "hang thuong gia", "business"),
    "economy": ("pho thong", "hang pho thong", "economy"),
    "first": ("hang nhat", "first", "cao cap nhat"),
    "high": ("uu tien", "quan trong", "gap", "high"),
    "medium": ("trung binh", "medium"),
    "low": ("thap", "khong gap", "low"),
    "daily": ("hang ngay", "moi ngay", "daily"),
    "weekly": ("hang tuan", "moi tuan", "weekly"),
    "monthly": ("hang thang", "moi thang", "monthly"),
    "yearly": ("hang nam", "moi nam", "yearly"),
    "on": ("bat", "mo", "on"),
    "off": ("tat", "dong", "off"),
    "unread": ("chua doc", "unread"),
    "read": ("da doc", "read"),
    "missed": ("cuoc goi nho", "nho", "missed"),
    "all": ("tat ca", "het", "all"),
}

#: Parameter-specific aliases take precedence over :data:`VALUE_ALIASES` so a
#: generic word (for example "cao" in "Cao Nguyên") cannot keep a value.
PARAM_ALIASES: dict[tuple[str, str], tuple[str, ...]] = {
    # Mention aliases only retain the canonical enum argument. They never
    # normalize a non-canonical value such as "momo" into "ewallet".
    ("payment", "ewallet"): ("vi", "vi dien tu", "vi dien thoai", "tra bang vi", "ewallet", "momo", "zalopay", "vnpay"),
    ("payment", "bank"): ("ngan hang", "tai khoan", "chuyen khoan", "the ngan hang", "bank"),
    ("payment", "cash"): ("tien mat", "cash"),
    ("seat_class", "business"): ("thuong gia", "hang thuong gia", "business"),
    ("seat_class", "economy"): ("pho thong", "hang pho thong", "economy"),
    ("seat_class", "first"): ("hang nhat", "first"),
    ("priority", "high"): ("uu tien", "quan trong", "gap", "high"),
    ("priority", "medium"): ("trung binh", "medium"),
    ("priority", "low"): ("thap", "khong gap", "low"),
    ("repeat", "daily"): ("hang ngay", "moi ngay", "daily"),
    ("repeat", "weekly"): ("hang tuan", "moi tuan", "weekly"),
    ("repeat", "monthly"): ("hang thang", "moi thang", "monthly"),
    ("repeat", "yearly"): ("hang nam", "moi nam", "yearly"),
    ("missed_only", "true"): ("cuoc goi nho", "cuoc goi bi nho", "goi nho", "missed"),
    ("unread_only", "true"): ("chua doc", "chua xem", "unread"),
    ("status", "unread"): ("chua doc", "chua xem"),
    ("status", "read"): ("da doc", "da xem"),
    # smart-home / appliance / bill / price / exercise enum values
    ("type", "light"): ("den", "den dien"),
    ("type", "plug"): ("o cam", "phich cam", "may bom", "thiet bi dien"),
    ("type", "curtain"): ("rem", "man cua"),
    ("type", "fan"): ("quat", "quat dien"),
    ("type", "washer"): ("may giat",),
    ("type", "dryer"): ("may say",),
    ("type", "fridge"): ("tu lanh",),
    ("type", "aircon"): ("dieu hoa", "may lanh"),
    ("type", "electricity"): ("dien", "hoa don dien"),
    ("type", "water"): ("nuoc", "hoa don nuoc"),
    ("type", "internet"): ("internet", "mang"),
    ("type", "phone"): ("dien thoai", "cuoc goi"),
    ("vehicle", "car4"): ("bon cho", "4 cho", "o to bon cho", "xe bon cho"),
    ("vehicle", "car7"): ("bay cho", "7 cho", "o to bay cho", "xe bay cho"),
    ("vehicle", "bike"): ("xe may", "xe om"),
    ("type", "tuition"): ("hoc phi", "tien hoc"),
    ("type", "tv"): ("truyen hinh", "ti vi", "tv"),
    # ``floor`` values in the catalog are small integers.
    ("floor", "0"): ("tret", "tang 0", "duoi nha"),
    ("floor", "1"): ("tang 1", "tang duoi", "duoi nha", "lau 1"),
    ("floor", "2"): ("tang 2", "tren lau", "lau 2"),
    ("floor", "3"): ("tang 3", "lau 3"),
}

#: Optional parameters that carry a date/time value.
_DATE_KEYS = frozenset(
    {
        "date",
        "date_from",
        "date_to",
        "since",
        "time",
        "due",
        "deadline",
        "start",
        "end",
        "birthday",
    }
)

_NUMBER_WORDS = {
    0: "khong",
    1: "mot",
    2: "hai",
    3: "ba",
    4: "bon",
    5: "nam",
    6: "sau",
    7: "bay",
    8: "tam",
    9: "chin",
    10: "muoi",
}

_WEEKDAYS = (
    "thu hai",
    "thu ba",
    "thu tu",
    "thu nam",
    "thu sau",
    "thu bay",
    "chu nhat",
)


def fold(value: str) -> str:
    """Lowercase and strip Vietnamese diacritics (reference ``fold``)."""

    text = unicodedata.normalize("NFD", str(value).lower().strip())
    return "".join(char for char in text if unicodedata.category(char) != "Mn").replace(
        "đ", "d"
    )


def _required_parameters(spec: Mapping[str, Any] | None) -> set[str]:
    if not spec:
        return set()
    parameters = spec.get("parameters")
    if not isinstance(parameters, Mapping):
        return set()
    required = parameters.get("required")
    if isinstance(required, (list, tuple, set)):
        return {str(item) for item in required}
    return set()


def _mention_tokens(text: str) -> list[str]:
    """Fold text and split it into lower-case alphanumeric words."""

    return re.findall(r"[a-z0-9]+", fold(text or ""))


def _contains_phrase(tokens: list[str], phrase: str) -> bool:
    """Whether ``phrase`` occurs as a contiguous word sequence in ``tokens``."""

    needle = _mention_tokens(phrase)
    if not needle:
        return False
    width = len(needle)
    return any(
        tokens[index : index + width] == needle
        for index in range(len(tokens) - width + 1)
    )


def _number_words(value: int) -> str:
    """Vietnamese words for small positive integers used in optional args."""

    if value in _NUMBER_WORDS:
        return _NUMBER_WORDS[value]
    if 11 <= value < 20:
        return "muoi " + (
            "lam" if value % 10 == 5 else _NUMBER_WORDS[value % 10]
        )
    if 20 <= value < 100:
        tens, ones = divmod(value, 10)
        if ones == 0:
            return f"{_NUMBER_WORDS[tens]} muoi"
        if ones == 1:
            return f"{_NUMBER_WORDS[tens]} muoi mot"
        if ones == 5:
            return f"{_NUMBER_WORDS[tens]} muoi lam"
        return f"{_NUMBER_WORDS[tens]} muoi {_NUMBER_WORDS[ones]}"
    if value == 100:
        return "mot tram"
    return ""


def _profile_text(context: Mapping[str, Any] | None) -> str:
    """Flatten the profile's values (not its keys) into searchable text."""

    if not context:
        return ""
    profile = context.get("user_profile")
    if not isinstance(profile, Mapping):
        return ""
    values: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, Mapping):
            for item in value.values():
                walk(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item)
        elif value is not None:
            values.append(str(value))

    walk(profile)
    return " ".join(values)


def _parse_datetime(value: Any) -> datetime | None:
    text = str(value).strip()
    if not text:
        return None
    for candidate in (text, text.replace("Z", "+00:00")):
        try:
            return datetime.fromisoformat(candidate)
        except ValueError:
            continue
    for fmt in (
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%d.%m.%Y",
        "%d/%m",
        "%d-%m",
        "%H:%M",
        "%H:%M:%S",
    ):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _date_literal_forms(value: datetime) -> set[str]:
    day, month, year = value.day, value.month, value.year
    forms = {
        value.strftime("%Y-%m-%d"),
        f"{day:02d}/{month:02d}/{year}",
        f"{day}/{month}/{year}",
        f"{day:02d}-{month:02d}-{year}",
        f"{day}-{month}-{year}",
        f"{day:02d}/{month:02d}",
        f"{day}/{month}",
        f"{day:02d}-{month:02d}",
        f"{day}-{month}",
        f"{day:02d}.{month:02d}",
        f"{day}.{month}",
    }
    if value.hour or value.minute:
        forms.add(value.strftime("%H:%M"))
    return forms


def _week_bounds(anchor: date, offset: int) -> tuple[date, date]:
    start = anchor - timedelta(days=anchor.weekday()) + timedelta(weeks=offset)
    return start, start + timedelta(days=6)


def _month_bounds(anchor: date, offset: int) -> tuple[date, date]:
    month_index = anchor.month - 1 + offset
    year = anchor.year + month_index // 12
    month = month_index % 12 + 1
    start = date(year, month, 1)
    if month == 12:
        end = date(year + 1, 1, 1) - timedelta(days=1)
    else:
        end = date(year, month + 1, 1) - timedelta(days=1)
    return start, end


def _date_mentioned(
    key: str,
    value: Any,
    token_lists: list[list[str]],
    raw_texts: list[str],
    context: Mapping[str, Any] | None,
) -> bool:
    """Whether a date argument is stated (absolutely or relatively)."""

    parsed = _parse_datetime(value)
    if parsed is None:
        return False
    target = parsed.date()

    folded_texts = [fold(text) for text in raw_texts if text]
    for form in _date_literal_forms(parsed):
        if any(form in text for text in folded_texts):
            return True

    day_words = _number_words(target.day)
    month_words = _number_words(target.month)
    for tokens in token_lists:
        if day_words and (
            _contains_phrase(tokens, f"ngay {day_words}")
            or _contains_phrase(tokens, f"mung {day_words}")
            or _contains_phrase(tokens, f"hom {day_words}")
        ):
            return True
        if month_words and _contains_phrase(tokens, f"thang {month_words}"):
            # A month is enough for a range bound; a single date also needs its
            # day (otherwise "tháng 11" would keep an arbitrary 2026-11-17).
            if key in {"date_from", "date_to"} or (
                day_words and _contains_phrase(tokens, day_words)
            ):
                return True
        if (
            day_words
            and month_words
            and _contains_phrase(tokens, day_words)
            and _contains_phrase(tokens, month_words)
        ):
            return True

    current = _parse_datetime((context or {}).get("current_time"))
    if current is None:
        return False
    today = current.date()
    for tokens in token_lists:
        delta = (target - today).days

        # Time-of-day expressions ("mười hai giờ trưa", "năm giờ chiều").
        if parsed.hour or parsed.minute:
            hour12 = parsed.hour % 12 or 12
            hour_words = _number_words(hour12)
            if parsed.hour < 12:
                period = "sang"
            elif parsed.hour == 12:
                period = "trua"
            elif parsed.hour < 18:
                period = "chieu"
            else:
                period = "toi"
            time_match = bool(hour_words) and _contains_phrase(
                tokens, f"{hour_words} gio"
            )
            if time_match and (
                _contains_phrase(tokens, period) or period == "sang"
            ):
                if delta == 0 or key == "since":
                    return True

        if delta == 0 and (
            _contains_phrase(tokens, "hom nay")
            or _contains_phrase(tokens, "ngay nay")
            or _contains_phrase(tokens, "nay")
        ):
            return True
        if delta == 1 and (
            _contains_phrase(tokens, "ngay mai")
            or _contains_phrase(tokens, "mai")
        ):
            return True
        if delta == -1 and (
            _contains_phrase(tokens, "hom qua")
            or _contains_phrase(tokens, "ngay qua")
        ):
            return True
        if delta == 2 and (
            _contains_phrase(tokens, "ngay mot")
            or _contains_phrase(tokens, "mot nua")
        ):
            return True

        for index, name in enumerate(_WEEKDAYS):
            if (
                target.weekday() == index
                and 0 <= delta <= 7
                and _contains_phrase(tokens, name)
            ):
                return True

        for offset, phrases in (
            (0, ("tuan nay", "trong tuan")),
            (1, ("tuan sau",)),
            (-1, ("tuan truoc",)),
        ):
            start, end = _week_bounds(today, offset)
            if start <= target <= end and any(
                _contains_phrase(tokens, phrase) for phrase in phrases
            ):
                return True

        for offset, phrases in (
            (0, ("thang nay", "trong thang")),
            (1, ("thang sau",)),
            (-1, ("thang truoc",)),
        ):
            start, end = _month_bounds(today, offset)
            if start <= target <= end and any(
                _contains_phrase(tokens, phrase) for phrase in phrases
            ):
                return True

        # A range-shaped request must keep the model's bounds instead of
        # silently turning "từ ... đến ..." into "list everything".
        if key in {"date_from", "date_to"} and (
            _contains_phrase(tokens, "tu")
            or _contains_phrase(tokens, "den")
            or _contains_phrase(tokens, "khoang")
        ):
            return True
    return False


#: Optional list-valued arguments where a phrase is enough to keep the value.
_LIST_MENTION_HINTS: dict[str, tuple[str, ...]] = {
    "attendees": ("moi", "tham du", "tham gia", "cuoc hop", "hop"),
    "cc": ("cc", "dong gui", "gui kem"),
}


def _leaf_values(value: Any):
    if isinstance(value, Mapping):
        for item in value.values():
            yield from _leaf_values(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _leaf_values(item)
    elif value is not None:
        yield value


def argument_mentioned(
    key: str,
    value: Any,
    utterance: str = "",
    context: Mapping[str, Any] | None = None,
) -> bool:
    """Whether an optional argument value was said or is in the profile.

    The check is deliberately conservative: a literal value, a known Vietnamese
    alias (``ewallet`` -> "ví"), a date expression, or a profile value keeps the
    argument.  Anything else is left to :data:`DROP_ARGS`.
    """

    if value is None:
        return False

    texts = [str(utterance or ""), _profile_text(context)]
    token_lists = [_mention_tokens(text) for text in texts]
    raw_texts = [text for text in texts if text]

    leaves = list(_leaf_values(value))
    if isinstance(value, (list, tuple, Mapping)) and leaves:
        # A list/dict is worth keeping when any leaf (a name, id, date) is
        # explicitly mentioned, or when the request wording implies it.
        if any(
            argument_mentioned(key, leaf, utterance, context)
            for leaf in leaves
        ):
            return True
        hints = _LIST_MENTION_HINTS.get(key, ())
        return any(
            _contains_phrase(tokens, phrase)
            for phrase in hints
            for tokens in token_lists
        )

    if isinstance(value, bool):
        # False is noise for these optional flags; True needs an explicit cue.
        if not value:
            return False
        candidates = PARAM_ALIASES.get((key, "true"), ())
    else:
        folded_value = fold(str(value))
        if folded_value:
            for tokens in token_lists:
                if _contains_phrase(tokens, folded_value):
                    return True
        candidates = PARAM_ALIASES.get((key, folded_value))
        if candidates is None:
            candidates = VALUE_ALIASES.get(folded_value, ())

    if any(
        _contains_phrase(tokens, phrase)
        for phrase in candidates
        for tokens in token_lists
    ):
        return True

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = int(value)
        words = _number_words(number)
        for tokens in token_lists:
            if str(number) in tokens:
                return True
            if words and _contains_phrase(tokens, words):
                return True

    if key in _DATE_KEYS or key.endswith("_date") or key.endswith("_at"):
        if _date_mentioned(key, value, token_lists, raw_texts, context):
            return True

    return False


def optional_arguments_dropped(
    tool_name: str,
    arguments: Mapping[str, Any] | None,
    catalog: Mapping[str, Any] | None = None,
    *,
    utterance: str = "",
    context: Mapping[str, Any] | None = None,
    preserve_when_mentioned: bool = True,
) -> dict[str, Any]:
    """Return the optional arguments that would be dropped.

    This is the same decision :func:`drop_optional_arguments` applies, exposed
    separately so the agent can record guard decisions in its trace.
    """

    prepared = dict(arguments or {})
    configured = DROP_ARGS.get(tool_name)
    if not configured:
        return {}
    required = _required_parameters((catalog or {}).get(tool_name))
    return {
        key: value
        for key, value in prepared.items()
        if key in configured
        and key not in required
        and (
            not preserve_when_mentioned
            or not argument_mentioned(key, value, utterance, context)
        )
    }


def drop_optional_arguments(
    tool_name: str,
    arguments: Mapping[str, Any] | None,
    catalog: Mapping[str, Any] | None = None,
    *,
    utterance: str = "",
    context: Mapping[str, Any] | None = None,
    preserve_when_mentioned: bool = True,
) -> dict[str, Any]:
    """Remove configured optional arguments that the user did not mention.

    A parameter is kept when:

    * the catalog marks it as required, so a malformed catalog entry can never
      make a valid call impossible;
    * the value (or a known Vietnamese alias) appears in the current utterance
      or in ``context.user_profile``;
    * a date value is stated absolutely or through a relative expression.

    Everything else in :data:`DROP_ARGS` is removed.

    Args:
        tool_name: Repaired tool name.
        arguments: Prepared arguments (after grounding / empty removal).
        catalog: Flattened ``{tool_name: tool_spec}`` mapping.
        utterance: Current ASR transcript (the user's last request).
        context: Sample context, used for ``user_profile`` and current time.

    Returns:
        A new argument dictionary without the configured optional keys.
    """

    prepared = dict(arguments or {})
    if not DROP_ARGS.get(tool_name):
        return prepared
    dropped = optional_arguments_dropped(
        tool_name,
        prepared,
        catalog,
        utterance=utterance,
        context=context,
        preserve_when_mentioned=preserve_when_mentioned,
    )
    return {key: value for key, value in prepared.items() if key not in dropped}


def scalars(value: Any, out: set[str]) -> None:
    """Collect every scalar in a JSON tree as a string.

    These are the values a later id may legitimately be copied from.
    """

    if isinstance(value, Mapping):
        for item in value.values():
            scalars(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            scalars(item, out)
    elif value is not None:
        out.add(str(value))


def list_ids(value: Any, kinds: dict[str, set[str]]) -> None:
    """Map ``id -> names of the lists holding an object with that id``.

    Example: ``{"contacts": [{"id": "c_08"}]}`` adds ``c_08 -> {"contacts"}``.
    """

    if isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(item, list):
                for entry in item:
                    if isinstance(entry, Mapping) and "id" in entry:
                        kinds.setdefault(str(entry["id"]), set()).add(str(key))
            list_ids(item, kinds)
    elif isinstance(value, (list, tuple)):
        for item in value:
            list_ids(item, kinds)


@dataclass
class IdGuard:
    """Reject invented ids and ids of the wrong kind before ``env.call``.

    The guard is seeded from the sample context (excluding history) and from the
    tool calls/results of earlier turns.  After every executed call, the result
    is added so later calls can reuse its ids.

    Args:
        seen: Every scalar string seen in the context, earlier calls or results.
        kinds: ``id -> list names`` for ids found inside lists of objects.
    """

    seen: set[str] = field(default_factory=set)
    kinds: dict[str, set[str]] = field(default_factory=dict)

    @classmethod
    def from_context(cls, context: Mapping[str, Any] | None) -> "IdGuard":
        """Seed a guard from a sample context and its history.

        This mirrors the reference agent exactly: the context contributes
        scalars only, history call *arguments* contribute scalars, and history
        *results* contribute both scalars and list-id kinds.  History text and
        the pipeline-injected ``tools_catalog`` are excluded so catalog
        examples cannot whitelist an invented id.
        """

        guard = cls()
        if not context:
            return guard

        base = {
            key: value
            for key, value in context.items()
            if key not in {"history", "tools_catalog"}
        }
        scalars(base, guard.seen)

        history = context.get("history")
        if isinstance(history, (list, tuple)):
            for turn in history:
                if not isinstance(turn, Mapping):
                    continue
                for call in turn.get("tool_calls") or []:
                    if isinstance(call, Mapping):
                        scalars(call.get("arguments"), guard.seen)
                for result in turn.get("tool_results") or []:
                    scalars(result, guard.seen)
                    list_ids(result, guard.kinds)
        return guard

    def add_value(self, value: Any) -> None:
        """Add every scalar and list-id mapping in ``value``."""

        scalars(value, self.seen)
        list_ids(value, self.kinds)

    def check(self, arguments: Mapping[str, Any] | None) -> str | None:
        """Return why an id argument cannot be right, else ``None``.

        Mirrors the reference rule: the value must have appeared in an earlier
        result/turn/context, and when it came from a list, the list name must
        start with the id's kind (``contact_id`` -> ``contacts``).
        """

        for key, value in (arguments or {}).items():
            if not (str(key).endswith("_id") and isinstance(value, str)):
                continue
            if value not in self.seen:
                return (
                    f"{key}={value!r} is not in any earlier result: get it from "
                    "the tool that lists or searches these first"
                )
            entity = fold(str(key)[:-3].split("_")[-1])[:4]
            lists = self.kinds.get(value)
            if lists and not any(fold(name).startswith(entity) for name in lists):
                return (
                    f"{value!r} is an id from {'/'.join(sorted(lists))}, not a "
                    f"{key}: get the {key} from the tool that provides it"
                )
        return None

    def as_dict(self) -> dict[str, Any]:
        """JSON-safe snapshot, useful in debug logs/tests."""

        return {
            "seen": sorted(self.seen),
            "kinds": {key: sorted(value) for key, value in self.kinds.items()},
        }

    def __len__(self) -> int:
        return len(self.seen)


def summarize_ids(value: Any) -> str:
    """Compact debug representation of the ids in a JSON value."""

    seen: set[str] = set()
    scalars(value, seen)
    return json.dumps(sorted(seen), ensure_ascii=False)

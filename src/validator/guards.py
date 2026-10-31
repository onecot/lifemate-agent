"""Hard guards ported from the 57.94 public pipeline.

Two failure modes are expensive in the competition because every executed call
is scored:

* a write call carrying optional parameters the user never mentioned
  (``payment``, ``note``, ``date_from`` ...);
* a call using an invented id, or an id of the wrong kind (a contact id passed
  as ``beneficiary_id``).

:data:`DROP_ARGS` removes the optional parameters that the training gold almost
never passes.  :class:`IdGuard` checks every ``*_id`` argument against the
scalars that appeared in the sample context, earlier turns, or earlier tool
results, and against the kind of list the id came from.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

__all__ = [
    "DROP_ARGS",
    "IdGuard",
    "drop_optional_arguments",
    "fold",
    "list_ids",
    "scalars",
    "summarize_ids",
]

#: Optional arguments the gold trajectories almost never pass.  The reference
#: agent measured <= 20% usage for reads and <= 6% for writes; dropping them
#: prevents a call from being scored as unmatched.  Entries for the held-out
#: apps are included because this project evaluates on public/private, not on
#: the team's dev split.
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


def drop_optional_arguments(
    tool_name: str,
    arguments: Mapping[str, Any] | None,
    catalog: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Remove configured optional arguments before validation.

    A parameter is kept when the catalog marks it as required, so a malformed
    catalog entry can never make a valid call impossible.

    Args:
        tool_name: Repaired tool name.
        arguments: Prepared arguments (after grounding / empty removal).
        catalog: Flattened ``{tool_name: tool_spec}`` mapping.

    Returns:
        A new argument dictionary without the configured optional keys.
    """

    prepared = dict(arguments or {})
    dropped = DROP_ARGS.get(tool_name)
    if not dropped:
        return prepared
    required = _required_parameters((catalog or {}).get(tool_name))
    return {
        key: value
        for key, value in prepared.items()
        if key not in dropped or key in required
    }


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

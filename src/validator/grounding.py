"""Conservative grounding of addresses and user identifiers.

The LLM must not invent a place or an ID.  This module maps only values that
are explicitly present in the sample context:

* place aliases such as "nhà", "công ty", "thành phố" to
  ``user_profile.home_address`` / ``work_address`` / ``city``;
* self references such as "tôi", "mình" to the matching profile field when the
  tool argument asks for a name, phone number or email.

Anything else is returned unchanged.  The wrapper in
:mod:`src.validator.validator` applies this before ``env.validate()``.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Mapping

from ..utils.context import user_profile

__all__ = [
    "PLACE_PARAMETERS",
    "Grounder",
    "catalog_map",
    "ground_arguments",
    "grounding",
    "normalize_text",
    "resolve_place",
]

#: Argument names that usually carry a human-readable place.
PLACE_PARAMETERS = frozenset(
    {
        "pickup",
        "dropoff",
        "location",
        "address",
        "origin",
        "destination",
        "start_address",
        "end_address",
        "from_address",
        "to_address",
        # Search-by-area parameters (maps.search_place, bike_rental.find_bikes,
        # parking.find): "gần nhà" -> the profile's home address.
        "near",
    }
)

_PLACE_ALIASES: dict[str, str] = {
    # home
    "nha": "home_address",
    "o nha": "home_address",
    "ve nha": "home_address",
    "toi nha": "home_address",
    "nha rieng": "home_address",
    "nha minh": "home_address",
    "nha cua toi": "home_address",
    "dia chi nha": "home_address",
    # work
    "cong ty": "work_address",
    "cho lam": "work_address",
    "co quan": "work_address",
    "van phong": "work_address",
    "noi lam viec": "work_address",
    "cong ty cua toi": "work_address",
    "dia chi cong ty": "work_address",
    # Explicit city names ("tp hcm", "sài gòn") are intentionally not remapped:
    # the user named a different city than the profile's default.
}

_PROFILE_ARG_ALIASES: dict[str, tuple[str, ...]] = {
    "name": ("name",),
    "contact_name": ("name",),
    "recipient_name": ("name",),
    "sender_name": ("name",),
    "phone": ("phone", "phone_number"),
    "recipient_phone": ("phone", "phone_number"),
    "email": ("email",),
    "recipient_email": ("email",),
}

_SELF_WORDS = frozenset(
    {
        "toi",
        "minh",
        "me",
        "ban than",
        "cua toi",
        "cua minh",
        "chinh toi",
    }
)


def normalize_text(value: str) -> str:
    """Fold Vietnamese accents, punctuation and whitespace for matching."""

    text = unicodedata.normalize("NFD", value.lower().strip())
    text = "".join(char for char in text if unicodedata.category(char) != "Mn")
    text = text.replace("đ", "d")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def catalog_map(catalog: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Flatten ``{"apps": [{"tools": [...]}]}`` into ``{tool_name: tool_spec}``."""

    result: dict[str, dict[str, Any]] = {}
    if not catalog:
        return result

    apps = catalog.get("apps")
    if not isinstance(apps, list):
        # Also accept an already flattened mapping: {tool_name: tool_spec}.
        for name, spec in catalog.items():
            if isinstance(name, str) and isinstance(spec, Mapping):
                result[name] = dict(spec)
        return result

    for app in apps:
        if not isinstance(app, Mapping):
            continue
        tools = app.get("tools")
        if not isinstance(tools, list):
            continue
        for tool in tools:
            if not isinstance(tool, Mapping):
                continue
            name = tool.get("name")
            if isinstance(name, str) and name:
                result[name] = dict(tool)
    return result


def resolve_place(value: str, context: Mapping[str, Any] | None) -> str:
    """Resolve a place alias from the user profile, or return ``value``."""

    profile = user_profile(context)
    profile_key = _PLACE_ALIASES.get(normalize_text(value))
    if profile_key:
        resolved = profile.get(profile_key)
        if isinstance(resolved, str) and resolved.strip():
            return resolved
    return value


def _resolve_self_reference(
    value: str,
    argument_name: str,
    context: Mapping[str, Any] | None,
) -> str:
    """Resolve "tôi"/"mình" for profile-backed arguments."""

    if normalize_text(value) not in _SELF_WORDS:
        return value
    profile_keys = _PROFILE_ARG_ALIASES.get(argument_name, ())
    profile = user_profile(context)
    for key in profile_keys:
        resolved = profile.get(key)
        if isinstance(resolved, str) and resolved.strip():
            return resolved
    return value


def ground_arguments(
    tool_name: str,
    arguments: Mapping[str, Any] | None,
    context: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Return a copy of ``arguments`` with conservative context grounding.

    Args:
        tool_name: Tool being called (kept for future tool-specific rules).
        arguments: Raw arguments proposed by the agent.
        context: Sample context containing ``user_profile``.

    Returns:
        A new argument dictionary.  Unknown values are left untouched.
    """

    del tool_name  # Reserved for tool-specific grounding rules.
    grounded = dict(arguments or {})
    for key, value in list(grounded.items()):
        if not isinstance(value, str):
            continue
        if key in PLACE_PARAMETERS:
            grounded[key] = resolve_place(value, context)
            continue
        if key in _PROFILE_ARG_ALIASES:
            grounded[key] = _resolve_self_reference(value, key, context)
    return grounded


def grounding(
    tool_name: str,
    arguments: Mapping[str, Any] | None,
    context: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Competition-spec alias for :func:`ground_arguments`."""

    return ground_arguments(tool_name, arguments, context)


class Grounder:
    """Stateful grounding helper carrying the split catalog."""

    def __init__(self, catalog: Mapping[str, Any] | None = None) -> None:
        self.catalog = catalog_map(catalog)

    def ground(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | None,
        context: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Apply :func:`ground_arguments`."""

        return ground_arguments(tool_name, arguments, context)

    def tool_spec(self, tool_name: str) -> dict[str, Any] | None:
        """Return the catalog entry for ``tool_name`` when available."""

        return self.catalog.get(tool_name)

"""Helpers for reading the per-sample context safely."""

from __future__ import annotations

from typing import Any, Mapping

__all__ = ["installed_apps", "installed_tool_names", "user_profile"]


def installed_apps(context: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return the ``installed_apps`` mapping, or an empty dict."""

    if not context:
        return {}
    value = context.get("installed_apps")
    return dict(value) if isinstance(value, Mapping) else {}


def installed_tool_names(context: Mapping[str, Any] | None) -> set[str]:
    """Return every tool name installed for this sample."""

    names: set[str] = set()
    for app in installed_apps(context).values():
        if not isinstance(app, Mapping):
            continue
        tools = app.get("tools")
        if isinstance(tools, list):
            names.update(tool for tool in tools if isinstance(tool, str))
    return names


def user_profile(context: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return the ``user_profile`` mapping, or an empty dict."""

    if not context:
        return {}
    value = context.get("user_profile")
    return dict(value) if isinstance(value, Mapping) else {}

"""Validate-before-call wrapper around ``zaic_tools.ToolEnv``.

The simulator rejects a call only on a schema error, but a rejected call is
still recorded in ``env.get_tool_calls()`` and therefore pollutes the
submission.  :class:`ToolExecutor` prevents that by running ``env.validate()``
first; only valid calls reach ``env.call()``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from ..types import ToolEnv, ToolResult
from .grounding import Grounder, catalog_map
from .guards import (
    DROP_ARGS,
    IdGuard,
    drop_optional_arguments,
    optional_arguments_dropped,
)

__all__ = [
    "DROP_ARGS",
    "ExecutionResult",
    "IdGuard",
    "ToolExecutor",
    "ValidationResult",
    "drop_empty_arguments",
    "drop_optional_arguments",
    "optional_arguments_dropped",
    "repair_tool_name",
]


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of ``env.validate()`` / a pre-call guard.

    ``stage`` lets the agent trace distinguish an id-guard rejection from a
    schema rejection or a failure inside ``env.call``.
    """

    ok: bool
    error: str | None = None
    stage: str = "validate"


@dataclass(frozen=True)
class ExecutionResult:
    """Everything that happened (or did not happen) for one tool call."""

    tool: str
    arguments: dict[str, Any]
    validation: ValidationResult
    result: ToolResult | None = None
    executed: bool = False

    @property
    def ok(self) -> bool:
        """Whether the tool ran and reported success."""

        return self.executed and bool((self.result or {}).get("ok", False))

    def as_feedback(self) -> dict[str, Any]:
        """JSON-safe payload that can be appended to the LLM conversation."""

        return {
            "tool": self.tool,
            "arguments": self.arguments,
            "executed": self.executed,
            "ok": self.ok,
            "validation_error": self.validation.error,
            "result": self.result,
        }


def drop_empty_arguments(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Remove ``None`` / empty values that add noise to a call.

    This mirrors the drop-arguments idea from the ``hienpd`` agent: optional
    parameters the model left blank are simply omitted.  ``False`` and ``0`` are
    meaningful values and are preserved.
    """

    return {
        key: value
        for key, value in arguments.items()
        if value is not None and value != "" and value != [] and value != {}
    }


def repair_tool_name(name: str, catalog: Mapping[str, Any]) -> str:
    """Try to fix small tool-name mistakes using the split catalog.

    Repairs are applied only when unambiguous.  Unknown names are returned
    unchanged so ``env.validate()`` can report the real error.
    """

    candidate = name.strip()
    if candidate in catalog:
        return candidate

    compact = re.sub(r"\s+", "", candidate)
    variants = {
        compact,
        compact.replace("-", "_"),
        compact.replace("-", "."),
        compact.replace("_", "."),
        compact.replace(".", "_"),
    }
    for variant in variants:
        if variant in catalog:
            return variant

    # "get_status" -> "smart_home.get_status" when exactly one tool matches.
    suffix_matches = [
        tool_name
        for tool_name in catalog
        if tool_name.endswith("." + compact) or tool_name.endswith(compact)
    ]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    return candidate


class ToolExecutor:
    """Ground, validate, then execute calls on one sample's environment.

    Args:
        env: Session returned by ``zaic_tools.ToolEnv`` for this sample.
        catalog: Split tool catalog, used for tool-name repair and DROP_ARGS.
        drop_empty_arguments: Remove blank optional arguments before validation.
        drop_optional_arguments: Remove configured optional arguments unless the
            user mentioned their value (``payment``, ``date_from`` ...).
        ground_places: Map place aliases from the sample context.
        repair_tool_names: Repair unambiguous tool-name typos.
        id_guard: Optional :class:`~src.validator.guards.IdGuard`; when set,
            every ``*_id`` argument is checked before ``env.validate()``.
    """

    def __init__(
        self,
        env: ToolEnv,
        catalog: Mapping[str, Any] | None = None,
        *,
        drop_empty_arguments: bool = True,
        drop_optional_arguments: bool = True,
        drop_optional_arguments_if_mentioned: bool = True,
        ground_places: bool = True,
        repair_tool_names: bool = True,
        id_guard: IdGuard | None = None,
    ) -> None:
        self.env = env
        self.catalog = catalog_map(catalog)
        self.drop_empty = drop_empty_arguments
        self.drop_optional = drop_optional_arguments
        self.preserve_mentioned_optional = drop_optional_arguments_if_mentioned
        self.grounder = Grounder(catalog) if ground_places else None
        self.repair_names = repair_tool_names
        self.id_guard = id_guard

    def prepare(
        self,
        tool: str,
        arguments: Mapping[str, Any] | None,
        context: Mapping[str, Any] | None = None,
        utterance: str = "",
    ) -> tuple[str, dict[str, Any]]:
        """Apply tool-name repair, grounding, DROP_ARGS and empty removal."""

        tool_name, prepared, _ = self.prepare_with_details(
            tool,
            arguments,
            context,
            utterance=utterance,
        )
        return tool_name, prepared

    def prepare_with_details(
        self,
        tool: str,
        arguments: Mapping[str, Any] | None,
        context: Mapping[str, Any] | None = None,
        utterance: str = "",
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        """Like :meth:`prepare`, but also return the dropped optional args.

        The third element is a ``{key: value}`` mapping of the arguments removed
        by the conditional :data:`DROP_ARGS` policy.  It is recorded in the
        agent trace so guard decisions can be audited without replaying a run.
        """

        tool_name = tool.strip() if isinstance(tool, str) else str(tool)
        if self.repair_names and self.catalog:
            tool_name = repair_tool_name(tool_name, self.catalog)

        prepared = dict(arguments or {})
        if self.grounder is not None:
            prepared = self.grounder.ground(tool_name, prepared, context)
        dropped: dict[str, Any] = {}
        if self.drop_optional:
            dropped = optional_arguments_dropped(
                tool_name,
                prepared,
                self.catalog,
                utterance=utterance,
                context=context,
                preserve_when_mentioned=self.preserve_mentioned_optional,
            )
            prepared = drop_optional_arguments(
                tool_name,
                prepared,
                self.catalog,
                utterance=utterance,
                context=context,
                preserve_when_mentioned=self.preserve_mentioned_optional,
            )
        if self.drop_empty:
            prepared = drop_empty_arguments(prepared)
        return tool_name, prepared, dropped

    def tool_kind(self, tool_name: str) -> str:
        """Return the catalog ``kind`` (``read``/``write``/``meta``)."""

        spec = self.catalog.get(tool_name) or {}
        return str(spec.get("kind") or "").lower()

    def is_write(self, tool_name: str) -> bool:
        """Whether a tool mutates state and must not be deduplicated across turns."""

        return self.tool_kind(tool_name) == "write"

    def validate(
        self,
        tool: str,
        arguments: Mapping[str, Any] | None = None,
    ) -> ValidationResult:
        """Run ``env.validate()`` without executing anything."""

        try:
            raw = self.env.validate(tool, dict(arguments or {}))
        except Exception as exc:  # noqa: BLE001 - feedback is better than a crash
            return ValidationResult(
                ok=False,
                error=f"validate failed: {type(exc).__name__}: {exc}",
            )
        if not isinstance(raw, Mapping):
            return ValidationResult(
                ok=False,
                error=f"validate returned {type(raw).__name__}, expected a mapping",
            )
        error = raw.get("error")
        return ValidationResult(
            ok=bool(raw.get("ok")),
            error=str(error) if error else None,
        )

    def call_prepared(
        self,
        tool: str,
        arguments: Mapping[str, Any] | None = None,
    ) -> ExecutionResult:
        """Guard, validate, then call an already-prepared tool call.

        ``prepare`` must have been applied first.  An id error or a schema error
        is returned as feedback and **never** reaches ``env.call()``, so the
        rejected call cannot appear in the submission.
        """

        tool_name = tool.strip() if isinstance(tool, str) else str(tool)
        prepared = dict(arguments or {})

        if self.id_guard is not None:
            id_error = self.id_guard.check(prepared)
            if id_error:
                return ExecutionResult(
                    tool=tool_name,
                    arguments=prepared,
                    validation=ValidationResult(
                        ok=False,
                        error=f"{id_error} (not executed)",
                        stage="id_guard",
                    ),
                    result=None,
                    executed=False,
                )

        validation = self.validate(tool_name, prepared)
        if not validation.ok:
            return ExecutionResult(
                tool=tool_name,
                arguments=prepared,
                validation=validation,
                result=None,
                executed=False,
            )

        try:
            raw_result = self.env.call(tool_name, prepared)
        except Exception as exc:  # noqa: BLE001 - keep the batch/loop alive
            return ExecutionResult(
                tool=tool_name,
                arguments=prepared,
                validation=ValidationResult(
                    ok=False,
                    error=f"call failed: {type(exc).__name__}: {exc} (not executed)",
                    stage="call",
                ),
                result=None,
                executed=False,
            )

        result: ToolResult = (
            dict(raw_result)
            if isinstance(raw_result, Mapping)
            else {"ok": False, "error": f"tool returned {type(raw_result).__name__}"}
        )
        if self.id_guard is not None:
            self.id_guard.add_value(result)

        return ExecutionResult(
            tool=tool_name,
            arguments=prepared,
            validation=validation,
            result=result,
            executed=True,
        )

    def call(
        self,
        tool: str,
        arguments: Mapping[str, Any] | None = None,
        context: Mapping[str, Any] | None = None,
        utterance: str = "",
    ) -> ExecutionResult:
        """Prepare, validate first, and call ``env.call()`` only when valid."""

        tool_name, prepared = self.prepare(
            tool,
            arguments,
            context,
            utterance=utterance,
        )
        return self.call_prepared(tool_name, prepared)

    def call_many(
        self,
        calls: Iterable[Mapping[str, Any]],
        context: Mapping[str, Any] | None = None,
    ) -> list[ExecutionResult]:
        """Execute a sequence of ``{"name"/"tool": ..., "arguments": ...}`` calls."""

        results: list[ExecutionResult] = []
        for call in calls:
            name = call.get("name") or call.get("tool")
            if not isinstance(name, str) or not name:
                continue
            arguments = call.get("arguments")
            if not isinstance(arguments, Mapping):
                arguments = {}
            results.append(self.call(name, arguments, context))
        return results

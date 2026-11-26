
from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from typing import Any

from safe_logging import log_handled_failure
from tools.registry import TOOLS_REGISTRY

logger = logging.getLogger(__name__)


@dataclass
class ToolDependencies:
    """Application-owned objects injected into tool callables."""

    corpus_repository: Any | None = None
    graph_repository: Any | None = None
    retrieval_facade: Any | None = None
    literature_authorizer: Any | None = None
    connector_fabric: Any | None = None


# Parameter name on the wrapper -> attribute on ToolDependencies.
# Optional injections may be None (tool refuses/uses defaults instead of failing config).
_INJECTED = {
    "get_paper_details": ("repository", "corpus_repository"),
    "retrieve_evidence": ("retrieval_facade", "retrieval_facade"),
}
_OPTIONAL_SCHOLARLY = (
    ("literature_authorizer", "literature_authorizer"),
    ("connector_fabric", "connector_fabric"),
)
_OPTIONAL_SCHOLARLY_WITH_RETRIEVAL = (
    *_OPTIONAL_SCHOLARLY,
    ("retrieval_facade", "retrieval_facade"),
)
_OPTIONAL_INJECTED = {
    "search_arxiv": _OPTIONAL_SCHOLARLY,
    "search_openalex": _OPTIONAL_SCHOLARLY,
    "resolve_doi": _OPTIONAL_SCHOLARLY,
    "federated_scholarly_search": _OPTIONAL_SCHOLARLY_WITH_RETRIEVAL,
    "query_research_graph": (("repository", "graph_repository"),),
}


# Capability class each registered tool belongs to. Local catalog/graph plus opt-in arXiv.
TOOL_CAPABILITY_CLASSES = {
    "search_papers": "literature",
    "retrieve_evidence": "literature",
    "get_paper_details": "literature",
    "query_research_graph": "literature",
    "search_arxiv": "literature",
    "search_openalex": "literature",
    "resolve_doi": "literature",
    "federated_scholarly_search": "literature",
}


class ToolExecutor:
    """Runs registered tools.

    With an ``authorizer`` (``permissions.PermissionAuthorizer``) each call's
    capability class is checked before arguments are bound or the tool runs; a
    tool with no known class is refused. Without one, tools run as before: they
    only read local stores.

    With ``events`` (``observability.RunEventRecorder`` or anything with its
    ``tool_call``) every call is reported with its outcome, duration, capability
    class and SHA-256 fingerprints of the validated arguments and the result.
    Arguments and results themselves are not reported.

    With a ``budget`` (``budget.manager.BudgetManager``) each call that passed
    authorisation and argument validation reserves one capability call before
    the tool runs; a refusal returns a failed envelope with the refusal's
    ``budget`` details and the tool does not run. The reservation is settled
    once, whether the tool succeeds or fails.
    """

    def __init__(
        self,
        dependencies: ToolDependencies | None = None,
        registry: dict[str, dict[str, Any]] | None = None,
        authorizer: Any = None,
        events: Any = None,
        budget: Any = None,
    ) -> None:
        if budget is not None and not callable(getattr(budget, "admit_capability_call", None)):
            raise TypeError("budget must provide admit_capability_call(name, capability_class)")
        self.dependencies = dependencies or ToolDependencies()
        self.registry = TOOLS_REGISTRY if registry is None else registry
        self.authorizer = authorizer
        self.events = events
        self.budget = budget

    def execute(self, name: str, arguments: Any) -> dict[str, Any]:
        """Run a single tool call and return a normalized envelope."""
        started = time.perf_counter()
        observed: dict[str, Any] = {}
        envelope = self._execute(name, arguments, observed)
        if self.events is not None:
            self._report(envelope, observed, (time.perf_counter() - started) * 1000.0)
        return envelope

    def _execute(self, name: str, arguments: Any, observed: dict[str, Any]) -> dict[str, Any]:
        tool_name = name.strip() if isinstance(name, str) else ""
        if not tool_name or tool_name not in self.registry:
            observed["error_code"] = "unknown_tool"
            return _error(name if isinstance(name, str) else "", "Unknown tool")
        observed["capability"] = TOOL_CAPABILITY_CLASSES.get(tool_name)

        if self.authorizer is not None:
            decision = self.authorizer.check_capability(TOOL_CAPABILITY_CLASSES.get(tool_name, "(unclassified tool)"))
            if not decision.allowed:
                observed.update(error_code="permission_denied", permission=decision.describe())
                return {**_error(tool_name, "Permission denied"), "permission": decision.describe()}

        entry = self.registry[tool_name]
        validated, error = _validate_arguments(entry.get("schema") or {}, arguments)
        if error is not None or validated is None:
            observed["error_code"] = "invalid_arguments"
            return _error(tool_name, error or "Invalid arguments")
        observed["input_fingerprint"] = _fingerprint(validated)
        observed["arguments"] = validated

        try:
            bound = _bind_dependencies(tool_name, validated, self.dependencies)
        except RuntimeError:
            log_handled_failure(logger, "Tool dependency is not configured")
            observed["error_code"] = "not_configured"
            return _error(tool_name, "Tool is not configured")

        reservation = None
        if self.budget is not None:
            from budget.errors import BudgetRefused

            try:
                reservation = self.budget.admit_capability_call(tool_name, TOOL_CAPABILITY_CLASSES.get(tool_name))
            except BudgetRefused as exc:
                observed.update(error_code=exc.code, budget=exc.details())
                return {**_error(tool_name, "Budget refused"), "budget": exc.details()}

        try:
            result = entry["function"](**bound)
        except Exception:
            log_handled_failure(logger, "Tool execution failed")
            observed["error_code"] = "execution_failed"
            return _error(tool_name, "Tool execution failed")
        finally:
            if reservation is not None:
                reservation.settle(error_code=observed.get("error_code"))

        observed["output_fingerprint"] = _fingerprint(result)
        return {
            "tool": tool_name,
            "ok": True,
            "result": result,
            "error": None,
        }

    def _report(self, envelope: dict[str, Any], observed: dict[str, Any], duration_ms: float) -> None:
        code = observed.get("error_code")
        outcome = "succeeded" if envelope.get("ok") else ("denied" if code == "permission_denied" else "failed")
        tool = envelope.get("tool") or "unknown"
        try:
            self.events.tool_call(
                tool,
                outcome=outcome,
                duration_ms=duration_ms,
                error_code=code,
                capability=observed.get("capability"),
                input_fingerprint=observed.get("input_fingerprint"),
                output_fingerprint=observed.get("output_fingerprint"),
                permission=observed.get("permission"),
            )
        except Exception:
            log_handled_failure(logger, "Tool event recording failed")
        live_op = getattr(self.events, "live_op_from_tool", None)
        if callable(live_op):
            try:
                live_op(
                    str(tool),
                    outcome=outcome,
                    arguments=observed.get("arguments") if isinstance(observed.get("arguments"), dict) else None,
                    result=envelope.get("result"),
                )
            except Exception:
                log_handled_failure(logger, "Live-ops event recording failed")


def _fingerprint(value: Any) -> str | None:
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(encoded).hexdigest()


def _error(tool: str, message: str) -> dict[str, Any]:
    return {
        "tool": tool,
        "ok": False,
        "result": None,
        "error": message,
    }


def _validate_arguments(
    schema: dict[str, Any],
    arguments: Any,
) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(arguments, dict):
        return None, "Arguments must be an object"

    input_schema = schema.get("input_schema")
    if not isinstance(input_schema, dict):
        return None, "Invalid arguments"

    properties = input_schema.get("properties") or {}
    required = input_schema.get("required") or []
    if input_schema.get("additionalProperties", True) is False:
        unexpected = [key for key in arguments if key not in properties]
        if unexpected:
            return None, "Unexpected argument"

    validated: dict[str, Any] = {}
    for field, spec in properties.items():
        if field not in arguments:
            if isinstance(spec, dict) and "default" in spec:
                validated[field] = spec["default"]
            continue
        value, error = _validate_value(spec if isinstance(spec, dict) else {}, arguments[field])
        if error is not None:
            return None, error
        validated[field] = value

    missing = [field for field in required if field not in validated]
    if missing:
        return None, "Missing required argument"
    return validated, None


def _validate_value(spec: dict[str, Any], value: Any) -> tuple[Any, str | None]:
    expected = spec.get("type")
    if expected == "string":
        if not isinstance(value, str):
            return None, "Invalid argument type"
    elif expected == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return None, "Invalid argument type"
        minimum = spec.get("minimum")
        maximum = spec.get("maximum")
        if (isinstance(minimum, int) and not isinstance(minimum, bool) and value < minimum) or (
            isinstance(maximum, int) and not isinstance(maximum, bool) and value > maximum
        ):
            return None, "Invalid argument value"
    elif expected is not None:
        return None, "Invalid argument type"

    allowed = spec.get("enum")
    if isinstance(allowed, list) and value not in allowed:
        return None, "Invalid argument value"
    return value, None


def _bind_dependencies(
    tool_name: str,
    arguments: dict[str, Any],
    dependencies: ToolDependencies,
) -> dict[str, Any]:
    bound = dict(arguments)
    injection = _INJECTED.get(tool_name)
    if injection is not None:
        parameter, attribute = injection
        dependency = getattr(dependencies, attribute)
        if dependency is None:
            raise RuntimeError(f"{tool_name} dependency is not configured")
        bound[parameter] = dependency
    for parameter, attribute in _OPTIONAL_INJECTED.get(tool_name, ()):
        bound[parameter] = getattr(dependencies, attribute)
    return bound

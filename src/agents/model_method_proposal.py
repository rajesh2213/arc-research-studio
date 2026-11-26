"""WF-05: validate model-proposed method candidates before evaluation.

Proposals are treated as data. They never execute as code. Malformed or
over-budget proposals are refused with typed reasons. Provenance records the
model identity and prompt fingerprint when supplied. The scripted
``propose_method`` generator remains the baseline path.
"""

from __future__ import annotations

from typing import Any

from persistence.repository import canonical_fingerprint

PROPOSAL_KIND = "model_method_proposal"
PROPOSAL_VERSION = 1

_REFUSED_MALFORMED = "malformed_proposal"
_REFUSED_OVER_BUDGET = "over_budget"
_REFUSED_EXECUTES_CODE = "proposal_would_execute_code"
_REFUSED_UNAUTHORIZED = "permission_refused"
_ACCEPTED = "accepted_for_capability_validation"


def validate_model_method_proposal(
    proposal: dict[str, Any] | None,
    *,
    model_identity: str | None = None,
    prompt_fingerprint: str | None = None,
    max_candidates: int = 3,
    existing_count: int = 0,
    permission_granted: bool = True,
    budget_remaining: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate one model-proposed method candidate without executing it."""
    base = {
        "kind": PROPOSAL_KIND,
        "schema_version": PROPOSAL_VERSION,
        "executes_as_code": False,
        "discovery_claim": False,
        "scripted_baseline_available": True,
        "model_identity": model_identity,
        "prompt_fingerprint": prompt_fingerprint,
    }
    if not permission_granted:
        return {
            **base,
            "status": "refused",
            "reason": _REFUSED_UNAUTHORIZED,
            "proposal": None,
        }
    if not isinstance(proposal, dict):
        return {
            **base,
            "status": "refused",
            "reason": _REFUSED_MALFORMED,
            "detail": "proposal must be an object",
            "proposal": None,
        }

    method = proposal.get("method") or proposal.get("proposed_method") or proposal.get("name")
    if not isinstance(method, str) or not method.strip():
        return {
            **base,
            "status": "refused",
            "reason": _REFUSED_MALFORMED,
            "detail": "method name is required",
            "proposal": None,
        }
    if existing_count >= max_candidates or max_candidates < 1:
        return {
            **base,
            "status": "refused",
            "reason": _REFUSED_OVER_BUDGET,
            "detail": f"candidate budget exhausted ({existing_count}/{max_candidates})",
            "proposal": None,
        }
    if isinstance(budget_remaining, dict):
        remaining_candidates = budget_remaining.get("candidates")
        if isinstance(remaining_candidates, int) and remaining_candidates <= 0:
            return {
                **base,
                "status": "refused",
                "reason": _REFUSED_OVER_BUDGET,
                "detail": "budget_remaining.candidates is 0",
                "proposal": None,
            }

    # Refuse anything that looks like executable payload.
    for key in ("code", "source_code", "python", "shell", "executable", "bytecode"):
        value = proposal.get(key)
        if value not in (None, "", [], {}):
            return {
                **base,
                "status": "refused",
                "reason": _REFUSED_EXECUTES_CODE,
                "detail": f"field {key!r} is not allowed on a method proposal",
                "proposal": None,
            }
    constraints = proposal.get("constraints") if isinstance(proposal.get("constraints"), dict) else {}
    if constraints.get("code_execution") not in (None, "none", False):
        return {
            **base,
            "status": "refused",
            "reason": _REFUSED_EXECUTES_CODE,
            "detail": "code_execution must be none",
            "proposal": None,
        }

    cleaned = {
        "method": method.strip(),
        "rationale": _text(proposal.get("rationale") or proposal.get("explanation")),
        "inputs": proposal.get("inputs") if isinstance(proposal.get("inputs"), dict) else {},
        "expected_outputs": list(proposal.get("expected_outputs") or [])
        if isinstance(proposal.get("expected_outputs"), list)
        else [],
        "constraints": {"code_execution": "none", **{k: v for k, v in constraints.items() if k != "code_execution"}},
        "provenance": {
            "origin": "model_proposed",
            "model_identity": model_identity,
            "prompt_fingerprint": prompt_fingerprint,
        },
    }
    cleaned["proposal_fingerprint"] = canonical_fingerprint(cleaned)
    return {
        **base,
        "status": _ACCEPTED,
        "reason": None,
        "proposal": cleaned,
        "next_step": "capability_validation",
        "note": (
            "Accepted as data for capability validation only. "
            "Not executed as code. Not a discovery claim. "
            "Scripted propose_method remains the baseline generator."
        ),
    }


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None

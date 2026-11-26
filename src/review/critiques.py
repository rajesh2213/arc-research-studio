"""Checkable critiques: proposed counterexamples routed to capabilities (RV-02).

An actionable objection that cannot be checked stays unresolved. It is not
dropped and it is not settled by another model's agreement.
"""

from __future__ import annotations

from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict

from capabilities.invocation import BoundCapability, CapabilityInvoker, InvocationEnvelope

CritiqueStatus = Literal["proposed", "verified", "refuted_candidate", "unresolved", "invalid"]


class ProposedCounterexample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    critique_id: str
    candidate_id: str
    claim: str
    input: dict[str, Any]
    expected_failure: str
    capability_id: str
    status: Literal["proposed"] = "proposed"


class CritiqueResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    critique_id: str
    candidate_id: str
    status: CritiqueStatus
    proposed: ProposedCounterexample
    verified: bool
    capability_envelope: dict[str, Any] | None = None
    message: str
    unresolved: bool = False


def proposed_counterexample(
    *,
    critique_id: str,
    candidate_id: str,
    claim: str,
    input: dict[str, Any],
    expected_failure: str,
    capability_id: str,
) -> ProposedCounterexample:
    return ProposedCounterexample(
        critique_id=critique_id,
        candidate_id=candidate_id,
        claim=claim,
        input=input,
        expected_failure=expected_failure,
        capability_id=capability_id,
    )


def check_critique(
    proposal: ProposedCounterexample,
    *,
    invoker: CapabilityInvoker,
    bound: BoundCapability,
    interpret: Callable[[Any, ProposedCounterexample], CritiqueStatus] | None = None,
) -> CritiqueResult:
    """Run the mechanical check for one proposed counterexample through CP-03."""
    if bound.capability_id != proposal.capability_id:
        return CritiqueResult(
            critique_id=proposal.critique_id,
            candidate_id=proposal.candidate_id,
            status="unresolved",
            proposed=proposal,
            verified=False,
            message="no capability is bound to check this critique",
            unresolved=True,
        )
    envelope = invoker.invoke(bound, proposal.input)
    if not envelope.ok:
        if envelope.failure_class in {"unavailable", "refused"}:
            return CritiqueResult(
                critique_id=proposal.critique_id,
                candidate_id=proposal.candidate_id,
                status="unresolved",
                proposed=proposal,
                verified=False,
                capability_envelope=envelope.as_body(),
                message="the critique cannot be checked with the available capability",
                unresolved=True,
            )
        return CritiqueResult(
            critique_id=proposal.critique_id,
            candidate_id=proposal.candidate_id,
            status="invalid",
            proposed=proposal,
            verified=False,
            capability_envelope=envelope.as_body(),
            message=envelope.error or "the capability refused the critique input",
            unresolved=False,
        )
    status = interpret(envelope.result, proposal) if interpret is not None else _default_interpret(envelope, proposal)
    return CritiqueResult(
        critique_id=proposal.critique_id,
        candidate_id=proposal.candidate_id,
        status=status,
        proposed=proposal,
        verified=status in {"verified", "refuted_candidate"},
        capability_envelope=envelope.as_body(),
        message=_message(status),
        unresolved=status == "unresolved",
    )


def _default_interpret(envelope: InvocationEnvelope, proposal: ProposedCounterexample) -> CritiqueStatus:
    result = envelope.result
    if isinstance(result, dict):
        if result.get("matches_expected_failure") is True or result.get("counterexample_holds") is True:
            return "refuted_candidate"
        if result.get("matches_expected_failure") is False or result.get("counterexample_holds") is False:
            return "proposed"
        if result.get("passed") is False and proposal.expected_failure:
            return "refuted_candidate"
    return "unresolved"


def _message(status: CritiqueStatus) -> str:
    return {
        "proposed": "The counterexample was proposed and not mechanically confirmed.",
        "verified": "The counterexample was mechanically verified.",
        "refuted_candidate": "The checked counterexample refutes the candidate under its declared failure condition.",
        "unresolved": "The objection could not be checked and remains open.",
        "invalid": "The critique input was rejected by the checking capability.",
    }[status]

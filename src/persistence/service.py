"""Explicit persistence boundary for one research workflow.

The research graph calls this service only when a caller passes it. A caller
that sets ``enabled`` and supplies a repository gets a durable write. A caller
that requests persistence without a repository gets an error, not an in-memory
success.
"""

from __future__ import annotations

from typing import Any

from agents.research_checkpoint import decisions_from_checkpoint, resume_research, validate_checkpoint
from persistence.checkpoint_store import SqlCheckpointStore
from persistence.errors import (
    FingerprintConflict,
    LifecycleError,
    PayloadInvalid,
    PersistenceError,
    PersistenceUnavailable,
    RecordNotFound,
    ResultNotPersisted,
)
from persistence.manifest import (
    build_run_manifest,
    permissions_record,
    run_configuration as manifest_configuration,
    validate_manifest,
    workspace_record,
)
from persistence.models import RESEARCH_RUN_SCHEMA_VERSION, RESEARCH_WORKFLOW_VERSION, TERMINAL_LIFECYCLES
from persistence.repository import ResearchRunRepository, canonical_fingerprint, hypothesis_for_storage
from persistence.reproduction import (
    REPRODUCED_COMPARISON,
    REPRODUCIBLE_CONFIGURATION,
    classify_computation_outcome,
    output_fingerprint,
    verify_cross_algorithm_reproduction,
    verify_reproduction,
)
from science.operation_contract import infer_operation


class ResearchPersistenceService:
    """Persist artifacts that the caller already produced."""

    def __init__(
        self,
        repository: ResearchRunRepository | None,
        *,
        enabled: bool,
        workspace: dict[str, Any] | None = None,
        permissions: dict[str, Any] | None = None,
    ) -> None:
        """``workspace`` is ``Workspace.manifest_record()`` and ``permissions`` is
        ``PermissionPolicy.record()``; every manifest of the run then records them."""
        self.repository = repository
        self.enabled = enabled
        self.workspace = None if workspace is None else workspace_record(workspace)
        self.permissions = None if permissions is None else permissions_record(permissions)

    def begin_run(
        self,
        *,
        run_id: str,
        question: str,
        configuration: dict[str, Any],
        stage: str | None = None,
    ) -> dict[str, Any] | None:
        """Create a run when persistence is enabled."""
        if not self.enabled:
            return None
        repository = self._repository()
        stored = repository.create_run(
            {
                "run_id": run_id,
                "question": question,
                "configuration": configuration,
                "schema_version": RESEARCH_RUN_SCHEMA_VERSION,
                "workflow_version": RESEARCH_WORKFLOW_VERSION,
                "stage": stage,
                "lifecycle": "running",
                "provenance": {
                    "store": "research-run",
                    "schema_version": RESEARCH_RUN_SCHEMA_VERSION,
                    "workflow_version": RESEARCH_WORKFLOW_VERSION,
                    "backend": repository.backend_label,
                },
            }
        )
        stored["backend"] = repository.backend_label
        stored["durable"] = repository.backend_label == "sqlite-file"
        return stored

    def transition(
        self,
        run_id: str,
        lifecycle: str,
        *,
        stage: str | None = None,
        stop_reason: str | None = None,
    ) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        return self._repository().transition_run(run_id, lifecycle, stage=stage, stop_reason=stop_reason)

    def persist_available(self, run_id: str, state: dict[str, Any]) -> dict[str, Any]:
        """Copy hypotheses and any attached science artifacts. The state dict is not mutated."""
        if not self.enabled:
            return {"persisted": False, "durable": False}
        repository = self._repository()

        # Upsert supplied hypotheses; omit the key to leave existing rows untouched.
        stored_hypotheses: list[dict[str, Any]] = []
        if "hypotheses" in state:
            for index, item in enumerate(state.get("hypotheses") or []):
                if isinstance(item, dict):
                    stored_hypotheses.append(
                        repository.upsert_hypothesis(run_id, hypothesis_for_storage(item, index))
                    )
        specification = state.get("specification_result")
        if isinstance(specification, dict) and isinstance(specification.get("specification"), dict):
            repository.upsert_specification(run_id, specification["specification"])
        computation = state.get("computation_result")
        if isinstance(computation, dict):
            repository.record_computation_with_provenance(run_id, _with_operation(computation))
        for partner in state.get("cross_algorithm_results") or []:
            if isinstance(partner, dict):
                repository.record_computation_with_provenance(run_id, _with_operation(partner))
        evaluation = state.get("evaluation_result")
        if isinstance(evaluation, dict):
            repository.upsert_evaluation(run_id, evaluation)
        return {
            "persisted": True,
            "durable": repository.backend_label == "sqlite-file",
            "backend": repository.backend_label,
            "hypothesis_count": len(stored_hypotheses),
            "hypotheses_established": [item.get("established") for item in stored_hypotheses],
        }

    def run_configuration(
        self,
        policy: dict[str, Any],
        formalisation: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return the configuration the graph stores for this policy."""
        return manifest_configuration(
            policy,
            self.workspace,
            self.permissions,
            formalisation=formalisation,
        )

    def _frozen_run_configuration(self, run_id: str, policy: dict[str, Any]) -> dict[str, Any]:
        """Return the immutable configuration stored on the run at begin_run.

        Manifests and resume checks must reuse this fingerprint. Rebuilding from
        the refinement policy alone omits formalisation and other fields frozen
        when the run started.
        """
        run = self._repository().get_run(run_id)
        configuration = run.get("configuration")
        if isinstance(configuration, dict) and configuration:
            return dict(configuration)
        return self.run_configuration(policy)

    def _persist_first_class_from_checkpoint(
        self, run_id: str, checkpoint: dict[str, Any]
    ) -> dict[str, Any]:
        """Write ST-02 first-class rows extracted from a checkpoint (schema v3+)."""
        from persistence.st02_records import FirstClassRecordStore, extract_first_class_from_checkpoint

        repository = self._repository()
        store = FirstClassRecordStore(repository.session_factory)
        extracted = extract_first_class_from_checkpoint(checkpoint)
        written = {"decisions": 0, "methods": 0, "reports": 0}
        for item in extracted["decisions"]:
            store.upsert_decision(
                run_id,
                decision_id=item["decision_id"],
                kind=item["kind"],
                payload=item["payload"],
            )
            written["decisions"] += 1
        for item in extracted["methods"]:
            store.upsert_method_record(
                run_id,
                record_id=item["record_id"],
                stage=item["stage"],
                payload=item["payload"],
            )
            written["methods"] += 1
        for item in extracted["reports"]:
            store.upsert_report(
                run_id,
                report_id=item["report_id"],
                format=item["format"],
                payload=item["payload"],
            )
            written["reports"] += 1
        return written

    def record_boundary(
        self,
        *,
        run_id: str,
        question: str,
        policy: dict[str, Any],
        checkpoint: dict[str, Any],
        hypotheses: list[dict[str, Any]],
        lifecycle: str,
        stage: str,
        stop_reason: str | None,
    ) -> dict[str, Any]:
        """Persist one resumable boundary after the work that produced it."""
        if not self.enabled:
            return {"persisted": False}
        repository = self._repository()
        artifacts = repository.list_artifacts(run_id)
        # Use the immutable configuration frozen at begin_run (includes formalisation).
        # Rebuilding from policy alone would drop formalisation and break resume checks.
        configuration = self._frozen_run_configuration(run_id, policy)
        manifest = build_run_manifest(
            run_id=run_id,
            question=question,
            configuration=configuration,
            refinement_policy=policy,
            artifacts=artifacts,
            checkpoint=checkpoint,
        )
        validate_manifest(manifest)
        stored = repository.save_resumable_boundary(
            run_id,
            manifest,
            checkpoint,
            lifecycle,
            stage,
            stop_reason,
            hypotheses,
        )
        stored["first_class"] = self._persist_first_class_from_checkpoint(run_id, checkpoint)
        stored["persisted"] = True
        stored["durable"] = repository.backend_label == "sqlite-file"
        return stored

    def checkpoint_decisions(self, *, run_id: str, checkpoint_id: str) -> dict[str, Any]:
        """Rebuild the E1 decisions of a stored terminal checkpoint. Nothing is written."""
        checkpoint = self._repository().load_checkpoint(run_id, checkpoint_id)
        return decisions_from_checkpoint(checkpoint)

    def resume_persisted(
        self,
        *,
        run_id: str,
        checkpoint_id: str,
        manifest_fingerprint: str,
        decision: dict[str, Any] | None = None,
        executor: Any = None,
        budget: Any = None,
    ) -> dict[str, Any]:
        """Load a checkpoint from the repository and continue a supported stage.

        ``budget`` is the run's restored ``BudgetManager``. When it is exhausted,
        or its deadline has passed, the resume stops before any further stage.
        """
        repository = self._repository()
        run = repository.get_run(run_id)
        try:
            stored_manifest = repository.get_manifest(run_id)
            validate_manifest(stored_manifest)
        except PayloadInvalid as exc:
            repository.record_event(run_id, "resume", "rejected", payload={"reason": "manifest"})
            raise ValueError("artifact_integrity_failure") from exc
        except RecordNotFound:
            repository.record_event(run_id, "resume", "rejected", payload={"reason": "manifest missing"})
            raise
        if stored_manifest["fingerprint"] != manifest_fingerprint:
            repository.record_event(
                run_id,
                "resume",
                "rejected",
                payload={"reason": "manifest fingerprint mismatch"},
            )
            raise FingerprintConflict("Manifest fingerprint does not match the stored manifest")
        try:
            checkpoint = repository.load_checkpoint(run_id, checkpoint_id)
            validate_checkpoint(checkpoint)
        except (ValueError, PayloadInvalid, RecordNotFound) as exc:
            reason = exc.args[0] if exc.args else "checkpoint"
            repository.record_event(run_id, "resume", "rejected", payload={"reason": str(reason)})
            raise
        artifacts = repository.list_artifacts(run_id)
        report = verify_reproduction(
            stored_manifest,
            stored_manifest,
            scope="resume",
            artifacts=artifacts,
            checkpoint=checkpoint,
        )
        if report["status"] != REPRODUCIBLE_CONFIGURATION:
            repository.record_event(
                run_id,
                "resume",
                "rejected",
                payload={"reason": report["status"], "differences": report["differences"], "missing": report["missing"]},
            )
            raise ValueError(report["status"])
        if run["configuration_fingerprint"] != stored_manifest["manifest"]["configuration_fingerprint"]:
            repository.record_event(
                run_id,
                "resume",
                "rejected",
                payload={"reason": "configuration fingerprint"},
            )
            raise FingerprintConflict(
                "Run configuration fingerprint does not match the stored manifest configuration"
            )
        fingerprint = checkpoint.get("fingerprint")
        if _resume_already_recorded(repository.list_events(run_id), fingerprint):
            repository.record_event(
                run_id,
                "resume",
                "rejected",
                fingerprint=fingerprint if isinstance(fingerprint, str) else None,
                payload={"reason": "duplicate resume"},
            )
            raise ValueError("Duplicate resume")
        if run["lifecycle"] in TERMINAL_LIFECYCLES:
            repository.record_event(run_id, "resume", "rejected", payload={"reason": "terminal"})
            raise LifecycleError("A terminal research run cannot be resumed")
        store = SqlCheckpointStore(repository, durable=repository.backend_label == "sqlite-file")
        try:
            result = resume_research(checkpoint, store=store, decision=decision, executor=executor, budget=budget)
        except ValueError as exc:
            repository.record_event(
                run_id,
                "resume",
                "rejected",
                fingerprint=fingerprint if isinstance(fingerprint, str) else None,
                payload={"reason": exc.args[0] if exc.args else "resume rejected"},
            )
            raise
        result_lifecycle = result.get("lifecycle")
        if isinstance(result_lifecycle, str) and result_lifecycle != run["lifecycle"]:
            try:
                settled = repository.settle_resumed_lifecycle(
                    run_id,
                    result_lifecycle,
                    stage="finish" if result_lifecycle in TERMINAL_LIFECYCLES else None,
                    stop_reason=result.get("stop_reason") if isinstance(result.get("stop_reason"), str) else None,
                    fingerprint=fingerprint if isinstance(fingerprint, str) else None,
                    payload={"lifecycle": result_lifecycle},
                )
            except LifecycleError:
                repository.record_event(
                    run_id,
                    "resume",
                    "rejected",
                    fingerprint=fingerprint if isinstance(fingerprint, str) else None,
                    payload={"reason": "lifecycle", "lifecycle": result_lifecycle},
                )
                raise
            result["persisted_lifecycle"] = settled["lifecycle"]
        result["execution_reproduced"] = False
        return result

    def complete_run(
        self,
        *,
        run_id: str,
        question: str,
        policy: dict[str, Any],
        lifecycle: str,
        stop_reason: str | None,
        checkpoint: dict[str, Any] | None = None,
        hypotheses: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        """Persist a terminal graph result, its manifest, and a lifecycle event."""
        if not self.enabled:
            return None
        repository = self._repository()
        artifacts = repository.list_artifacts(run_id)
        configuration = self._frozen_run_configuration(run_id, policy)
        manifest = build_run_manifest(
            run_id=run_id,
            question=question,
            configuration=configuration,
            refinement_policy=policy,
            artifacts=artifacts,
            checkpoint=checkpoint,
        )
        event = {
            "event_type": "lifecycle",
            "status": lifecycle,
            "fingerprint": manifest["fingerprint"],
            "payload": {"stop_reason": stop_reason, "stage": "finish"},
        }
        if checkpoint is not None:
            stored = repository.save_resumable_boundary(
                run_id,
                manifest,
                checkpoint,
                lifecycle,
                "finish",
                stop_reason,
                hypotheses,
                event=event,
            )
            stored["first_class"] = self._persist_first_class_from_checkpoint(run_id, checkpoint)
            return stored
        return repository.record_terminal_run(run_id, manifest, lifecycle, "finish", stop_reason, event)

    def begin_computation(self, run_id: str, operation: str, request: dict[str, Any]) -> dict[str, Any]:
        """Record an intent before a computation. This does not run it."""
        repository = self._repository()
        fingerprint = canonical_fingerprint({"operation": operation, "request": request})
        event = repository.record_event(
            run_id,
            "computation_intent",
            "intended",
            fingerprint=fingerprint,
            payload={"operation": operation, "request": request, "execution": "not_confirmed"},
        )
        event["execution_outcome"] = "uncertain"
        return event

    def complete_computation(
        self,
        run_id: str,
        result: dict[str, Any],
        *,
        intent_fingerprint: str,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Store a result that has already been produced. A failed write stays uncertain."""
        try:
            return self._repository().store_computation_result(
                run_id,
                result,
                intent_fingerprint=intent_fingerprint,
                task_id=task_id,
            )
        except PersistenceError as exc:
            raise ResultNotPersisted("Computation result was not persisted", result) from exc

    def execute_registered(
        self,
        run_id: str,
        operation: str,
        request: dict[str, Any],
        *,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Record intent, run the registered operation, then store the result."""
        from science.registry import run_registered_computation

        intent = self.begin_computation(run_id, operation, request)
        result = run_registered_computation(operation, request)
        dumped = result.model_dump(mode="json")
        dumped["operation"] = operation
        stored = self.complete_computation(
            run_id,
            dumped,
            intent_fingerprint=intent["fingerprint"],
            task_id=task_id,
        )
        return {
            "result": dumped,
            "stored": stored,
            "intent_fingerprint": intent["fingerprint"],
            "execution_outcome": "completed",
        }

    def computation_outcome(self, run_id: str, intent_fingerprint: str) -> str:
        """Return not_run, uncertain, or completed. An uncertain result is not rerun."""
        return classify_computation_outcome(self._repository().list_events(run_id), intent_fingerprint)

    def compare_registered_rerun(
        self,
        run_id: str,
        operation: str,
        request: dict[str, Any],
        original: dict[str, Any],
    ) -> dict[str, Any]:
        """Rerun one registered operation and compare outputs without replacing the original row."""
        from science.registry import run_registered_computation

        fresh = run_registered_computation(operation, request).model_dump(mode="json")
        fresh["operation"] = operation
        return self._record_rerun(run_id, operation, output_fingerprint(original), output_fingerprint(fresh))

    def reproduce_cross_algorithm(self, run_id: str, report: dict[str, Any]) -> dict[str, Any]:
        """Rebuild a report's cross-algorithm comparison from this run's stored manifest and records."""
        repository = self._repository()
        outcome = verify_cross_algorithm_reproduction(repository.get_manifest(run_id), report, repository.list_artifacts(run_id))
        reproduced = outcome["status"] == REPRODUCED_COMPARISON
        event = repository.record_event(
            run_id,
            "reproduction_rerun",
            "matched" if reproduced else "differed",
            fingerprint=outcome["report_fingerprint"] if reproduced else None,
            payload={
                "operation": "cross_algorithm_comparison",
                "status": outcome["status"],
                "differences": outcome["differences"],
                "missing": outcome["missing"],
                "execution_reproduced": outcome["execution_reproduced"],
                "configuration_agreement_is_not_execution": True,
                "cross_platform_bitwise_reproducibility": False,
            },
        )
        return {**outcome, "event_id": event["event_id"]}

    def compare_evaluation_rerun(
        self,
        run_id: str,
        request: dict[str, Any],
        specification: dict[str, Any],
        original: dict[str, Any],
    ) -> dict[str, Any]:
        """Rerun C4 and compare its result fingerprint with the stored evaluation.

        A stored evaluation without its recorded request is not rerun, so it can
        never be reported as matching.
        """
        from science.evaluation import evaluate_experiment, evaluation_request_fingerprint

        recorded = evaluation_request_fingerprint(original)
        if recorded is None:
            return {
                "status": "insufficient_metadata",
                "execution_reproduced": False,
                "configuration_agreement_is_not_execution": True,
                "cross_platform_bitwise_reproducibility": False,
                "missing": [f"evaluation_request:{original.get('result_id')}"],
            }
        fresh = evaluate_experiment({"request": request, "specification": specification}).model_dump(mode="json")
        original_fingerprint = original.get("result_fingerprint")
        fresh_fingerprint = fresh.get("result_fingerprint")
        match = (
            isinstance(original_fingerprint, str)
            and original_fingerprint == fresh_fingerprint
            and fresh.get("status") == original.get("status")
            and recorded == original.get("request_fingerprint") == fresh.get("request_fingerprint")
        )
        return self._record_rerun(
            run_id,
            "evaluate_experiment",
            original_fingerprint if isinstance(original_fingerprint, str) else "",
            fresh_fingerprint if isinstance(fresh_fingerprint, str) else "",
            match=match,
        )

    def _record_rerun(
        self,
        run_id: str,
        operation: str,
        original_fingerprint: str,
        fresh_fingerprint: str,
        *,
        match: bool | None = None,
    ) -> dict[str, Any]:
        compared = original_fingerprint == fresh_fingerprint if match is None else match
        event_fingerprint = fresh_fingerprint if len(fresh_fingerprint) == 64 else None
        event = self._repository().record_event(
            run_id,
            "reproduction_rerun",
            "matched" if compared else "differed",
            fingerprint=event_fingerprint,
            payload={
                "operation": operation,
                "original_fingerprint": original_fingerprint,
                "execution_reproduced": compared,
                "configuration_agreement_is_not_execution": True,
                "cross_platform_bitwise_reproducibility": False,
            },
        )
        return {
            "status": "outputs_match" if compared else "outputs_differ",
            "execution_reproduced": compared,
            "configuration_agreement_is_not_execution": True,
            "cross_platform_bitwise_reproducibility": False,
            "event_id": event["event_id"],
        }

    def _repository(self) -> ResearchRunRepository:
        if self.repository is None:
            raise PersistenceUnavailable("Persistence was requested but no repository is available")
        return self.repository


def _resume_already_recorded(events: list[dict[str, Any]], fingerprint: object) -> bool:
    return any(
        event.get("event_type") == "resume"
        and event.get("status") == "resumed"
        and event.get("fingerprint") == fingerprint
        for event in events
    )


def _with_operation(result: dict[str, Any]) -> dict[str, Any]:
    """Label an unlabelled result when its identity is unambiguous; the repository rejects the rest."""
    if "operation" in result:
        return result
    operation = infer_operation(result)
    return result if operation is None else {**result, "operation": operation}

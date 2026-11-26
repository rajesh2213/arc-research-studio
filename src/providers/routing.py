"""Role-based model routing (MP-03).

``ModelRouter`` sends each research role to the provider and model the
workspace routes it to (``routing.<role>``, or ``routing.default`` when the
role has no route of its own; the source is recorded). It never invents a
provider or model: a role without a route, or a routed model without a built
provider, fails with ``RoutingFailed``.

Every attempt goes through ``ModelProvider.generate`` with a ``CallContext``,
so PM-01 authorisation, then the budget gate (price, context window, worst-case
reservation), then the call, then reconciliation apply to each one alike.
After a failed attempt the router tries the next explicitly configured
alternative only when the failure code is listed for it: ``fallback_on`` moves
to the next ``fallbacks`` target, ``escalate_on`` to the next ``escalation``
target. Each list is finite and used once per request, every extra attempt
reserves one retry from the run budget as well as its own call, and any other
failure (permission, credential, authentication, budget, deadline, context,
pricing) is raised as is. Before an alternative is called it is checked
without side effects: it must be built, carry only classified data, be allowed
by the permission policy (local-only included) and have a usable price and a
known context window that fits the request; an ineligible alternative is
skipped and recorded, never called. An exhausted budget stops all further
attempts because the gate refuses them.

Routing events (``RunEventRecorder.routing``) record the selected model, each
fallback and escalation with its reason and the model that failed, skipped
candidates and routing failures; each call's model-call event records the
same role, attempt and reason. Prompts, responses and credentials are never
recorded.

``RoutedModel`` is the graph-facing model: ``with_structured_output(Schema)``
routes by the role whose output ``Schema`` is (``SCHEMA_ROLES``).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel

from budget.errors import BudgetRefused
from budget.estimate import estimate_request
from config.workspace import RouteConfig, RouteTarget, WorkspaceConfig
from permissions.policy import classify_model_input
from providers.base import CallContext, ModelProvider, ProviderError, StructuredResult
from providers.capabilities import (
    capability_path_problem,
    capability_refusal_message,
    role_required_capabilities,
)

# Output schema name -> the workspace role that produces it.
SCHEMA_ROLES = {
    "ResearchPlan": "planner",
    "SynthesisResult": "synthesizer",
    "ResearchGap": "gap_detector",
    "Hypothesis": "hypothesis_generator",
    "ResearchCritique": "critic",
    "ResearchTaskPlan": "research_task_planner",
    "PhysicsComputationPlan": "physics_computation",
    "EvidenceJudgement": "evidence_judge",
}
_OUTCOMES = {"primary": "selected", "fallback": "fallback", "escalation": "escalated"}


class RoutingFailed(ProviderError):
    """No configured model could serve the request. ``reason`` is a code; ``original`` the first failed call, if any."""

    def __init__(self, reason: str, message: str, *, role: str, original: ProviderError | None = None) -> None:
        super().__init__(
            "routing_failed",
            message,
            identity=original.identity if original is not None else None,
            usage=original.usage if original is not None else None,
            budget=original.budget if original is not None else None,
        )
        self.reason = reason
        self.role = role
        self.original = original


class ModelRouter:
    """Routes roles to the built providers of one workspace, under one budget and one permission authorizer."""

    def __init__(
        self,
        config: WorkspaceConfig,
        providers: Iterable[ModelProvider],
        *,
        budget: Any,
        authorizer: Any,
        events: Any = None,
    ) -> None:
        if not isinstance(config, WorkspaceConfig):
            raise TypeError("config must be a validated WorkspaceConfig")
        if not callable(getattr(budget, "admit_model_call", None)):
            raise TypeError("budget must provide admit_model_call")
        if not callable(getattr(authorizer, "authorize_model_call", None)) or getattr(authorizer, "policy", None) is None:
            raise TypeError("authorizer must be a PermissionAuthorizer")
        self.config = config
        self.budget = budget
        self.authorizer = authorizer
        self.policy = authorizer.policy
        self.events = events
        self.cost_mode_policy: dict[str, Any] | None = None
        self.providers: dict[tuple[str, str], ModelProvider] = {}
        for provider in providers:
            if not isinstance(provider, ModelProvider):
                raise TypeError("providers must be ModelProvider instances")
            identity = provider.identity
            declared = config.providers.get(identity.provider)
            if declared is None:
                raise ValueError(f"provider {identity.provider!r} is not declared in the workspace")
            if declared.locality != identity.locality:
                raise ValueError(f"provider {identity.provider!r} is declared {declared.locality} but built as {identity.locality}")
            if provider.authorizer is not authorizer:
                raise ValueError(f"{identity.label} must use the run's permission authorizer")
            if provider.budget is not None and provider.budget is not budget:
                raise ValueError(f"{identity.label} is already gated by another budget")
            key = (identity.provider, identity.model)
            if key in self.providers:
                raise ValueError(f"{identity.label} is given twice")
            self.providers[key] = provider
        for role, route in config.routing.items():
            for target in (route, *route.fallbacks, *route.escalation):
                self._check_wiring(role, target)
        for provider in self.providers.values():
            provider.budget = budget
            if events is not None:
                events.observe_provider(provider)

    def _check_wiring(self, role: str, target: RouteTarget) -> None:
        provider = self.providers.get((target.provider, target.model))
        if provider is None:
            return
        label = provider.identity.label
        if target.max_output_tokens is not None and provider.output_token_limit != target.max_output_tokens:
            raise ValueError(
                f"routing.{role}: {label} is configured with max_output_tokens {target.max_output_tokens} "
                f"but the provider sends {provider.output_token_limit}"
            )
        reported = provider.identity.context_length
        if target.context_length is not None and reported is not None and reported != target.context_length:
            raise ValueError(f"routing.{role}: {label} is configured with context_length {target.context_length} but reports {reported}")

    @property
    def local_only(self) -> bool:
        return any(scope is not None and scope.local_only for scope in self.policy.scopes.values())

    def set_cost_mode_policy(self, policy: dict[str, Any] | None) -> None:
        """: attach economical/balanced/high_rigor routing preferences for this run."""
        self.cost_mode_policy = dict(policy) if isinstance(policy, dict) else None

    def classify_role(self, role: str, schema: type[BaseModel] | None = None) -> str:
        from efficiency.task_classes import classify_operation

        schema_name = schema.__name__ if schema is not None else None
        return classify_operation(role, schema_name=schema_name)

    def route_for(self, role: str) -> tuple[RouteConfig, str]:
        route = self.config.routing.get(role)  # type: ignore[call-overload]
        if route is not None:
            return route, "role"
        route = self.config.routing.get("default")
        if route is not None:
            return route, "default"
        self._event("failed", role, None, 1, "primary", error_code="no_route")
        raise RoutingFailed("no_route", f"no route is configured for role {role!r} and there is no default route", role=role)

    def generate(self, role: str, schema: type[BaseModel], value: Any) -> StructuredResult[Any]:
        """Serve one request for ``role``: the primary target, then configured alternatives on listed failures."""
        route, source = self.route_for(role)
        task_class = self.classify_role(role, schema)
        # Prefer tools/registry for tool_only/no_llm — still LLM-routed when the graph asks a schema,
        # but economical mode disables strong escalations.
        alternatives = {"fallback": list(route.fallbacks), "escalation": list(route.escalation)}
        policy = self.cost_mode_policy or {}
        if policy.get("prefer_cheap_models") and not policy.get("allow_strong_reasoner"):
            alternatives["escalation"] = []
        if task_class == "cheap" and policy.get("prefer_cheap_models"):
            alternatives["escalation"] = []
        target: RouteTarget = route
        kind, reason, attempt = "primary", "primary", 1
        failed_model: str | None = None
        original: ProviderError | None = None
        while True:
            provider = self.providers.get((target.provider, target.model))
            if kind == "primary":
                if provider is None:
                    self._event("failed", role, target, attempt, reason, error_code="provider_unavailable")
                    raise RoutingFailed("provider_unavailable", f"{target.provider}/{target.model} is routed for {role!r} but was not built", role=role)
                # M2: capability path is checked before dispatch; permission/budget stay on generate().
                cap_problem = self._capability_ineligible(target, role=role)
                if cap_problem is not None:
                    self._event("failed", role, target, attempt, reason, error_code=cap_problem)
                    raise RoutingFailed(
                        cap_problem,
                        capability_refusal_message(
                            cap_problem,
                            provider=target.provider,
                            model=target.model,
                            required=role_required_capabilities(role),
                        ),
                        role=role,
                    )
            else:
                problem = self._ineligible(target, provider, schema, value, role=role)
                if problem is not None:
                    self._event("skipped", role, target, attempt, reason, failed_model=failed_model, error_code=problem)
                    if not alternatives[kind]:
                        self._event("failed", role, None, attempt, reason, failed_model=failed_model, error_code="no_eligible_alternative")
                        raise RoutingFailed(
                            "no_eligible_alternative",
                            f"no configured {kind} for {role!r} is eligible after {original.code if original else 'a failure'}",
                            role=role,
                            original=original,
                        ) from original
                    target = alternatives[kind].pop(0)
                    continue
            assert provider is not None
            self._event(_OUTCOMES[kind], role, target, attempt, reason, failed_model=failed_model, locality=provider.identity.locality)
            context = CallContext(
                role=role,
                attempt=attempt,
                reason=reason,
                source=source,
                failed_model=failed_model,
                context_length=target.context_length,
            )
            try:
                return provider.generate(schema, value, context=context)
            except ProviderError as exc:
                original = original or exc
                if exc.code in route.fallback_on and alternatives["fallback"]:
                    kind = "fallback"
                elif exc.code in route.escalate_on and alternatives["escalation"]:
                    kind = "escalation"
                else:
                    raise
                failed_model = provider.identity.label
                attempt += 1
                reason = f"{kind}:{exc.code}"
                target = alternatives[kind].pop(0)

    def _capability_ineligible(self, target: RouteTarget, *, role: str | None = None) -> str | None:
        """M2 capability-path refusal code, or None when the path is complete."""
        declared = self.config.providers.get(target.provider)
        if declared is None:
            return None
        return capability_path_problem(
            kind=declared.kind,
            provider_config=declared,
            model=target.model,
            required=role_required_capabilities(role),
        )

    def _ineligible(
        self,
        target: RouteTarget,
        provider: ModelProvider | None,
        schema: type[BaseModel],
        value: Any,
        *,
        role: str | None = None,
    ) -> str | None:
        """Why an alternative may not be called, checked without calling anything; None when it may."""
        if provider is None:
            return "provider_unavailable"
        cap_problem = self._capability_ineligible(target, role=role)
        if cap_problem is not None:
            return cap_problem
        identity = provider.identity
        classes, unknown = classify_model_input(value)
        if unknown:
            return "unclassified_data"
        if self.local_only and identity.locality != "local":
            return "local_only"
        decision = self.policy.check_model_call(identity.provider, classes, locality=identity.locality)
        if not decision.allowed:
            return f"permission_{decision.reason}"
        prices = getattr(self.budget, "prices", None)
        if prices is not None and not prices.quote(identity.provider, identity.model, identity.locality).callable:
            return "pricing_unavailable"
        try:
            estimate_request(provider, schema, value, configured_context=target.context_length)
        except BudgetRefused as exc:
            return exc.code
        return None

    def _event(
        self,
        outcome: str,
        role: str,
        target: RouteTarget | None,
        attempt: int,
        reason: str,
        *,
        failed_model: str | None = None,
        error_code: str | None = None,
        locality: str | None = None,
    ) -> None:
        hook = getattr(self.events, "routing", None)
        if not callable(hook):
            return
        hook(
            outcome,
            role=role,
            provider=target.provider if target is not None else None,
            model=target.model if target is not None else None,
            locality=locality,
            attempt=attempt,
            reason=reason,
            failed_model=failed_model,
            error_code=error_code,
        )


class _RoutedOutput:
    def __init__(self, router: ModelRouter, schema: type[BaseModel], role: str) -> None:
        self.router = router
        self.schema = schema
        self.role = role

    def invoke(self, value: Any) -> Any:
        return self.router.generate(self.role, self.schema, value).output

    def invoke_with_metadata(self, value: Any) -> StructuredResult[Any]:
        return self.router.generate(self.role, self.schema, value)


class RoutedModel:
    """The research graph's model: each ``with_structured_output(Schema)`` call is routed by the schema's role."""

    model_name = "routed"

    def __init__(self, router: ModelRouter, roles: dict[str, str] | None = None) -> None:
        if not isinstance(router, ModelRouter):
            raise TypeError("router must be a ModelRouter")
        self.router = router
        self.roles = dict(SCHEMA_ROLES if roles is None else roles)

    @property
    def budget(self) -> Any:
        return self.router.budget

    def role_for(self, schema: type[BaseModel]) -> str:
        return self.roles.get(schema.__name__, "default")

    def with_structured_output(self, schema: type[BaseModel]) -> _RoutedOutput:
        if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
            raise TypeError("schema must be a Pydantic model class")
        return _RoutedOutput(self.router, schema, self.role_for(schema))

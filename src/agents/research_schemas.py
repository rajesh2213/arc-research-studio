from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer, model_validator


class ResearchPlan(BaseModel):
    """Structured plan for an ARC research investigation."""

    model_config = ConfigDict(extra="forbid")

    subquestions: list[str] = Field(
        description="Specific subquestions needed to answer the research question.",
        min_length=1,
    )

    search_queries: list[str] = Field(
        description="Queries to search the research paper corpus.",
        min_length=1,
    )

    required_evidence: list[str] = Field(
        description="Evidence required to support the final research conclusions.",
        min_length=1,
    )


class ResearchTask(BaseModel):
    """One planning task. Recording it does not run retrieval, code, or an experiment."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    task_type: Literal[
        "retrieve_evidence",
        "verify_claim",
        "investigate_contradiction",
        "investigate_gap",
        "plan_experiment",
    ]
    description: str
    purpose: str
    dependencies: list[str] = Field(default_factory=list)
    required_inputs: list[str] = Field(min_length=1)
    expected_outputs: list[str] = Field(min_length=1)
    completion_criteria: str
    required_evidence: list[str] = Field(min_length=1)
    status: Literal["pending", "blocked", "ready", "completed", "failed"]
    attempts: int = 0
    evidence_references: list[str] = Field(default_factory=list)
    claim_ids: list[str] = Field(default_factory=list)
    gap_id: str | None = None
    hypothesis_id: str | None = None
    assumptions: list[str] = Field(default_factory=list)
    executed: bool = False

    @field_validator(
        "task_id",
        "description",
        "purpose",
        "completion_criteria",
    )
    @classmethod
    def _required_text(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("gap_id", "hypothesis_id")
    @classmethod
    def _optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _nonblank(value)

    @field_validator(
        "dependencies",
        "required_inputs",
        "expected_outputs",
        "required_evidence",
        "evidence_references",
        "claim_ids",
        "assumptions",
    )
    @classmethod
    def _text_lists(cls, values: list[str]) -> list[str]:
        return _nonblank_items(values)

    @field_validator("executed")
    @classmethod
    def _not_executed(cls, value: bool) -> bool:
        if value is not False:
            raise ValueError("executed must be false")
        return value

    @field_validator("attempts")
    @classmethod
    def _attempts(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("attempts must be a non-negative integer")
        return value


class ResearchTaskPlan(BaseModel):
    """A validated task plan. It is not a completed investigation."""

    model_config = ConfigDict(extra="forbid")

    question: str
    objectives: list[str] = Field(min_length=1)
    subquestions: list[str] = Field(min_length=2)
    tasks: list[ResearchTask] = Field(min_length=1)
    assumptions: list[str] = Field(min_length=1)
    unresolved_questions: list[str] = Field(default_factory=list)
    coverage: Literal["partial", "complete"]
    planning_status: Literal["validated"]
    limitation: str | None = None

    @field_validator("question")
    @classmethod
    def _required_question(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("objectives", "subquestions", "assumptions", "unresolved_questions")
    @classmethod
    def _text_lists(cls, values: list[str]) -> list[str]:
        return _nonblank_items(values)

    @field_validator("limitation")
    @classmethod
    def _optional_limitation(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _nonblank(value)


class ResearchClaim(BaseModel):
    """One synthesized statement and the retrieved ids related to it.

    ``support_status`` is an evidence label. It is not a calibrated probability,
    and a citation is not proof that the cited text entails the claim.
    """

    model_config = ConfigDict(extra="forbid")

    claim_id: str
    text: str
    support_status: Literal["supported", "contested", "insufficient", "unresolved"]
    supporting_references: list[str] = Field(default_factory=list)
    contradicting_references: list[str] = Field(default_factory=list)
    unresolved_references: list[str] = Field(default_factory=list)
    cited_references: list[str] = Field(default_factory=list)
    basis: str
    verification: Literal[
        "quoted_in_source",
        "negation_polarity",
        "citation_only",
        "unresolved_wording",
    ]

    @field_validator("claim_id", "text", "basis")
    @classmethod
    def _required_text(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator(
        "supporting_references",
        "contradicting_references",
        "unresolved_references",
        "cited_references",
    )
    @classmethod
    def _references(cls, values: list[str]) -> list[str]:
        return _nonblank_items(values)


class SynthesisResult(BaseModel):
    """Structured synthesis of retrieved research evidence."""

    model_config = ConfigDict(extra="forbid")

    methods: list[str] = Field(
        description="Methods described in the retrieved research papers.",
        min_length=1,
    )

    agreements: list[str] = Field(
        description="Findings or conclusions that multiple sources agree on.",
    )

    contradictions: list[str] = Field(
        description="Conflicting findings or conclusions across sources.",
    )

    limitations: list[str] = Field(
        description="Limitations reported by the papers or identified in their evidence.",
    )

    evidence_references: list[str] = Field(
        description="Paper IDs or chunk IDs supporting the synthesized findings.",
        min_length=1,
    )

    claims: list[ResearchClaim] = Field(
        default_factory=list,
        description=(
            "Optional model-supplied claim drafts. The graph replaces a non-empty "
            "list with assessed claim records. An empty list means the graph "
            "derives claims from the synthesis text."
        ),
    )


class GapEvidence(BaseModel):
    """One retrieved id used to motivate an inferred gap. This is not a new finding."""

    model_config = ConfigDict(extra="forbid")

    paper_id: str
    finding: str
    how_it_supports_gap: str

    @field_validator("paper_id", "finding", "how_it_supports_gap")
    @classmethod
    def _required_text(cls, value: str) -> str:
        return _nonblank(value)


class ResearchGap(BaseModel):
    """An inferred gap. It is not an observed result and not a hypothesis."""

    model_config = ConfigDict(extra="forbid")

    gap: str
    evidence: list[GapEvidence]
    why_unsolved: str

    @field_validator("gap", "why_unsolved")
    @classmethod
    def _required_text(cls, value: str) -> str:
        return _nonblank(value)


class CritiqueWeakness(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issue: str
    severity: Literal["demonstrated", "potential"]
    why_it_matters: str

    @field_validator("issue", "why_it_matters")
    @classmethod
    def _required_text(cls, value: str) -> str:
        return _nonblank(value)


class CritiqueCounterexample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenario: str
    why_it_challenges_hypothesis: str

    @field_validator("scenario", "why_it_challenges_hypothesis")
    @classmethod
    def _required_text(cls, value: str) -> str:
        return _nonblank(value)


class CritiqueBaseline(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline: str
    reason: str

    @field_validator("baseline", "reason")
    @classmethod
    def _required_text(cls, value: str) -> str:
        return _nonblank(value)


class CritiqueTest(BaseModel):
    """A proposed check. Recording it does not run it."""

    model_config = ConfigDict(extra="forbid")

    test: str
    what_it_decides: str
    metric: str

    @field_validator("test", "what_it_decides", "metric")
    @classmethod
    def _required_text(cls, value: str) -> str:
        return _nonblank(value)


class ResearchCritique(BaseModel):
    """A critique of a proposal. It is not a completed experiment."""

    model_config = ConfigDict(extra="forbid")

    weaknesses: list[CritiqueWeakness]
    counterexamples: list[CritiqueCounterexample]
    missing_baselines: list[CritiqueBaseline]
    proposed_tests: list[CritiqueTest]

    @model_validator(mode="after")
    def _has_a_point(self) -> "ResearchCritique":
        if not (self.weaknesses or self.counterexamples or self.missing_baselines or self.proposed_tests):
            raise ValueError("critique is empty")
        return self


def _nonblank(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("must be a string")
    stripped = value.strip()
    if not stripped:
        raise ValueError("must not be blank")
    return stripped


def _nonblank_items(values: list[str]) -> list[str]:
    return [_nonblank(item) for item in values]


class EquationSymbol(BaseModel):
    """A name used in an unparsed expression, with a plain-language definition."""

    model_config = ConfigDict(extra="forbid")

    symbol: str
    definition: str

    @field_validator("symbol", "definition")
    @classmethod
    def _required_text(cls, value: str) -> str:
        return _nonblank(value)


class HypothesisEquation(BaseModel):
    """An optional expression stored as text.

    Acceptance means the expression and its symbol definitions are present.
    It does not parse, execute, or certify the expression.
    """

    model_config = ConfigDict(extra="forbid")

    expression: str
    symbols: list[EquationSymbol] = Field(min_length=1)

    @field_validator("expression")
    @classmethod
    def _required_expression(cls, value: str) -> str:
        return _nonblank(value)


CLAIM_VARIABLE = "n"
COUNT_VARIABLE = "count"
MAX_CLAIM_SIZE = 64
MAX_PROOF_STEPS = 64
MAX_PROOF_POINT = 1024
PROOF_RULES = (
    "derived_bound",
    "rational_identity",
    "base_cases",
    "shifted_nonnegative_coefficients",
    "induction",
    "split_domain",
    "conclude_claim",
    "recurrence_base_cases",
    "recurrence_induction",
)
PROOF_ASSUMPTIONS = (
    "n_is_integer",
    "n_at_least_domain_low",
    "keys_as_claimed",
    "registered_operation_version",
    "derived_bound_as_stated",
)
ProofRule = Literal[
    "derived_bound",
    "rational_identity",
    "base_cases",
    "shifted_nonnegative_coefficients",
    "induction",
    "split_domain",
    "conclude_claim",
    "recurrence_base_cases",
    "recurrence_induction",
]
ProofAssumption = Literal[
    "n_is_integer", "n_at_least_domain_low", "keys_as_claimed", "registered_operation_version", "derived_bound_as_stated"
]
# h is n // 2 in a recurrence cost term.
HALF_VARIABLE = "h"
RECURRENCE_ASSUMPTIONS = (
    "n_is_positive_integer",
    "split_floor_half_then_ceil_half",
    "merge_cost_between_p_and_p_plus_q_minus_1",
    "halves_sorted_independently",
    "registered_operation_version",
)
RecurrenceAssumption = Literal[
    "n_is_positive_integer",
    "split_floor_half_then_ceil_half",
    "merge_cost_between_p_and_p_plus_q_minus_1",
    "halves_sorted_independently",
    "registered_operation_version",
]
RECURRENCE_RULES = frozenset({"recurrence_base_cases", "recurrence_induction"})
_QUANTITY_RULES = frozenset({"derived_bound", "conclude_claim", *RECURRENCE_RULES})
_INEQUALITY_RULES = frozenset(
    {"derived_bound", "shifted_nonnegative_coefficients", "induction", "split_domain", *RECURRENCE_RULES}
)
_POINT_RULES = frozenset({"base_cases", "recurrence_base_cases"})


def _plain_int(value: object) -> object:
    if isinstance(value, bool) or (value is not None and not isinstance(value, int)):
        raise ValueError("integers are required")
    return value


class ProofStep(BaseModel):
    """One step of a proof obligation: ``left relation right``, stated for every integer
    n >= ``domain_low`` (``base_cases``: only at ``points``).

    In ``derived_bound``, ``conclude_claim`` and recurrence steps ``left`` is ``count``, the
    claim's quantity on any arrangement; every other expression uses only n. ``uses`` names
    earlier steps. Acceptance checks form only; whether the step holds is the proof checker's job.
    """

    model_config = ConfigDict(extra="forbid")

    step_id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    rule: ProofRule
    left: str
    relation: Literal["=", "<=", ">="]
    right: str
    domain_low: int = Field(ge=1, le=MAX_PROOF_POINT)
    points: list[Annotated[int, Field(ge=1, le=MAX_PROOF_POINT)]] = Field(default_factory=list, max_length=MAX_CLAIM_SIZE)
    reference: str | None = None
    uses: list[str] = Field(default_factory=list, max_length=3)

    @field_validator("domain_low", mode="before")
    @classmethod
    def _plain_domain(cls, value: object) -> object:
        return _plain_int(value)

    @field_validator("points", mode="before")
    @classmethod
    def _plain_points(cls, value: object) -> object:
        if isinstance(value, list):
            for item in value:
                _plain_int(item)
        return value

    @model_validator(mode="after")
    def _well_formed(self) -> "ProofStep":
        from science.expressions import Equation, ExpressionError, Var, free_names, parse_expression

        try:
            left, right = parse_expression(self.left), parse_expression(self.right)
        except ExpressionError as exc:
            raise ValueError(f"proof step {self.step_id} expression rejected: {exc.code}") from None
        if isinstance(left, Equation) or isinstance(right, Equation):
            raise ValueError("proof step sides must be expressions, not equations")
        if self.rule in _QUANTITY_RULES:
            if not (isinstance(left, Var) and left.name == COUNT_VARIABLE):
                raise ValueError(f"{self.rule} must state count on its left side")
        elif not free_names(left) <= {CLAIM_VARIABLE}:
            raise ValueError("proof step expressions may use only the variable n")
        if not free_names(right) <= {CLAIM_VARIABLE}:
            raise ValueError("proof step expressions may use only the variable n")
        if self.rule == "rational_identity" and self.relation != "=":
            raise ValueError("rational_identity states an equality")
        if self.rule in _INEQUALITY_RULES and self.relation == "=":
            raise ValueError(f"{self.rule} states an inequality")
        if bool(self.points) != (self.rule in _POINT_RULES) or len(set(self.points)) != len(self.points):
            raise ValueError("base-case rules, and only they, list distinct points")
        if (self.reference is not None) != (self.rule == "derived_bound"):
            raise ValueError("derived_bound, and only derived_bound, names a bound reference")
        if len(set(self.uses)) != len(self.uses) or self.step_id in self.uses:
            raise ValueError("a step may not use itself or repeat a dependency")
        return self


class RecurrenceSpec(BaseModel):
    """An explicit halving recurrence for one end of a derived per-size bound.

    T(base_size) = base_value and, for n > base_size,
    T(n) = T(floor(n/2)) + T(ceil(n/2)) + cost, where cost is a polynomial in n and
    h = n // 2. Only this form exists: the two subproblems are the fixed tokens
    ``floor_half`` and ``ceil_half``, in that order. ``end`` says whether T bounds the
    quantity from above (``maximum``) or below (``minimum``). Acceptance checks form only;
    whether the recurrence is the registered one is the proof checker's job.
    """

    model_config = ConfigDict(extra="forbid")

    form: Literal["halving"]
    quantity: Literal["insertion_sort_comparisons", "merge_sort_comparisons", "heap_sort_comparisons"]
    end: Literal["maximum", "minimum"]
    base_size: int
    base_value: str
    subproblems: list[Literal["floor_half", "ceil_half"]]
    cost: str
    operation_version: str
    tie_rule: str
    assumptions: list[RecurrenceAssumption]

    @field_validator("base_size", mode="before")
    @classmethod
    def _plain_base(cls, value: object) -> object:
        return _plain_int(value)

    @field_validator("operation_version", "tie_rule")
    @classmethod
    def _required_text(cls, value: str) -> str:
        return _nonblank(value)

    @model_validator(mode="after")
    def _supported_form(self) -> "RecurrenceSpec":
        from science.expressions import Equation, ExpressionError, exact_fraction, free_names, is_polynomial, parse_expression

        if self.base_size != 1:
            raise ValueError("only the base size 1 is supported")
        if self.subproblems != ["floor_half", "ceil_half"]:
            raise ValueError("subproblems must be exactly floor_half then ceil_half")
        if sorted(self.assumptions) != sorted(RECURRENCE_ASSUMPTIONS):
            raise ValueError("recurrence must state every required assumption exactly once")
        try:
            base, cost = parse_expression(self.base_value), parse_expression(self.cost)
        except ExpressionError as exc:
            raise ValueError(f"recurrence expression rejected: {exc.code}") from None
        if isinstance(base, Equation) or free_names(base) or exact_fraction(base) is None:
            raise ValueError("recurrence base value must be a rational constant")
        if isinstance(cost, Equation) or not free_names(cost) <= {CLAIM_VARIABLE, HALF_VARIABLE}:
            raise ValueError("recurrence cost may use only n and h")
        if not is_polynomial(cost, CLAIM_VARIABLE, HALF_VARIABLE):
            raise ValueError("recurrence cost must be a polynomial in n and h")
        return self


class ProofObligation(BaseModel):
    """A claimed derivation of a structured claim from a derived bound by the listed rules.

    Steps may use only earlier steps, so dependencies cannot be circular. The last step,
    and only it, concludes the claim. Every assumption in ``PROOF_ASSUMPTIONS`` must be stated.
    Recurrence rules need ``recurrence``, and ``recurrence`` needs a recurrence rule.
    Acceptance checks form only; it does not mean the derivation is correct.
    """

    model_config = ConfigDict(extra="forbid")

    method: Literal["checked_derivation"]
    rules: list[ProofRule] = Field(min_length=1)
    assumptions: list[ProofAssumption]
    bound_reference: str
    domain_low: int = Field(ge=1, le=MAX_CLAIM_SIZE)
    domain_high: Annotated[int, Field(ge=1, le=MAX_CLAIM_SIZE)] | None
    steps: list[ProofStep] = Field(min_length=1, max_length=MAX_PROOF_STEPS)
    recurrence: RecurrenceSpec | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_recurrence(self, handler: Any) -> dict[str, Any]:
        # Obligations without a recurrence dump exactly as D2.14 obligations did, so their records still reproduce.
        dumped = handler(self)
        if isinstance(dumped, dict) and dumped.get("recurrence") is None:
            dumped.pop("recurrence", None)
        return dumped

    @field_validator("domain_low", "domain_high", mode="before")
    @classmethod
    def _plain_domain(cls, value: object) -> object:
        return _plain_int(value)

    @field_validator("bound_reference")
    @classmethod
    def _required_reference(cls, value: str) -> str:
        return _nonblank(value)

    @model_validator(mode="after")
    def _ordered(self) -> "ProofObligation":
        if len(set(self.rules)) != len(self.rules):
            raise ValueError("proof rules must be unique")
        if sorted(self.assumptions) != sorted(PROOF_ASSUMPTIONS):
            raise ValueError("proof must state every required assumption exactly once")
        seen: set[str] = set()
        for step in self.steps:
            if step.step_id in seen:
                raise ValueError("proof step ids must be unique")
            if not set(step.uses) <= seen:
                raise ValueError(f"proof step {step.step_id} uses a missing or later step (circular or forward dependency)")
            if step.rule not in self.rules:
                raise ValueError(f"proof step {step.step_id} uses an undeclared rule")
            if step.rule == "derived_bound" and step.reference != self.bound_reference:
                raise ValueError("derived_bound must name the obligation's bound reference")
            seen.add(step.step_id)
        if [step.rule == "conclude_claim" for step in self.steps].count(True) != 1 or self.steps[-1].rule != "conclude_claim":
            raise ValueError("exactly one step, the last, must conclude the claim")
        if any(step.rule in RECURRENCE_RULES for step in self.steps) != (self.recurrence is not None):
            raise ValueError("recurrence rules need a stated recurrence, and a stated recurrence needs a recurrence rule")
        return self


class HypothesisClaim(BaseModel):
    """A checkable form of the hypothesis: for every integer n in [low, high] (every n >= low
    when ``high`` is none) and every arrangement of the input's keys, ``quantity`` stands in
    ``relation`` to ``formula`` evaluated at n.

    The keys are 0..n-1 (distinct) or, with ``key_repeat`` g >= 2, v // g for v in 0..n-1.
    ``formula`` uses the constrained expression grammar with the single variable n and must be
    finite at every n in the range; without an upper end it must be a polynomial in n.
    ``reference`` optionally names the derived bound the claim is about (``source@version``).
    ``proof`` optionally carries a derivation to be checked. Acceptance checks form only; it
    says nothing about truth.
    """

    model_config = ConfigDict(extra="forbid")

    quantity: Literal["insertion_sort_comparisons", "merge_sort_comparisons", "heap_sort_comparisons"]
    scope: Literal["every_arrangement"]
    relation: Literal["<=", ">=", "="]
    formula: str
    variable: Literal["n"]
    low: int = Field(ge=1, le=MAX_CLAIM_SIZE)
    high: Annotated[int, Field(ge=1, le=MAX_CLAIM_SIZE)] | None
    key_repeat: int | None = Field(default=None, ge=2, le=MAX_CLAIM_SIZE)
    reference: str | None = None
    proof: ProofObligation | None = None

    @field_validator("low", "high", "key_repeat", mode="before")
    @classmethod
    def _plain_integer(cls, value: object) -> object:
        if isinstance(value, bool) or (value is not None and not isinstance(value, int)):
            raise ValueError("range bounds and key_repeat must be integers")
        return value

    @model_serializer(mode="wrap")
    def _omit_absent_proof(self, handler: Any) -> dict[str, Any]:
        # Claims without a proof dump exactly as D2.13 claims did, so their records still reproduce.
        dumped = handler(self)
        if isinstance(dumped, dict) and dumped.get("proof") is None:
            dumped.pop("proof", None)
        return dumped

    @field_validator("formula")
    @classmethod
    def _required_formula(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("reference")
    @classmethod
    def _required_reference(cls, value: str | None) -> str | None:
        return None if value is None else _nonblank(value)

    @model_validator(mode="after")
    def _checkable(self) -> "HypothesisClaim":
        from science.expressions import Equation, ExpressionError, evaluate, free_names, is_polynomial, parse_expression

        if self.high is not None and self.low > self.high:
            raise ValueError("claim range is empty")
        try:
            parsed = parse_expression(self.formula)
        except ExpressionError as exc:
            raise ValueError(f"claim formula rejected: {exc.code}") from None
        if isinstance(parsed, Equation):
            raise ValueError("claim formula must be an expression, not an equation")
        if not free_names(parsed) <= {CLAIM_VARIABLE}:
            raise ValueError("claim formula may use only the variable n")
        if self.high is None and not is_polynomial(parsed, CLAIM_VARIABLE):
            raise ValueError("a claim without an upper end needs a polynomial formula")
        if self.proof is not None and (self.proof.domain_low, self.proof.domain_high) != (self.low, self.high):
            raise ValueError("proof domain must equal the claim's domain")
        if self.proof is not None and self.proof.recurrence is not None and self.proof.recurrence.quantity != self.quantity:
            raise ValueError("proof recurrence must be for the claim's quantity")
        for size in range(self.low, (self.high or MAX_CLAIM_SIZE) + 1):
            try:
                evaluate(parsed, {CLAIM_VARIABLE: float(size)})
            except ExpressionError as exc:
                raise ValueError(f"claim formula undefined at n = {size}: {exc.code}") from None
        return self


class HypothesisVariables(BaseModel):
    """Roles in a proposed test. Overlapping roles are rejected."""

    model_config = ConfigDict(extra="forbid")

    independent: list[str] = Field(min_length=1)
    dependent: list[str] = Field(min_length=1)
    controlled: list[str] = Field(default_factory=list)

    @field_validator("independent", "dependent", "controlled")
    @classmethod
    def _required_names(cls, values: list[str]) -> list[str]:
        return _nonblank_items(values)

    @model_validator(mode="after")
    def _roles_do_not_overlap(self) -> "HypothesisVariables":
        independent = set(self.independent)
        dependent = set(self.dependent)
        controlled = set(self.controlled)
        if len(independent) != len(self.independent) or len(dependent) != len(self.dependent):
            raise ValueError("variable names must be unique within each role")
        if len(controlled) != len(self.controlled):
            raise ValueError("variable names must be unique within each role")
        if independent & dependent:
            raise ValueError("a variable cannot be both independent and dependent")
        if controlled & (independent | dependent):
            raise ValueError("a controlled variable cannot also be independent or dependent")
        return self


class Hypothesis(BaseModel):
    """A proposed, falsifiable hypothesis.

    This record does not mean the hypothesis is novel, proven, or correct.
    ``evidence_references`` support the motivation or premises only after a
    separate check against supplied evidence.
    """

    model_config = ConfigDict(extra="forbid")

    hypothesis: str
    motivation: str
    proposed_method: str
    variables: HypothesisVariables
    assumptions: list[str] = Field(min_length=1)
    equation: HypothesisEquation | None = None
    predictions: list[str] = Field(min_length=1)
    failure_conditions: list[str] = Field(min_length=1)
    evidence_references: list[str] = Field(min_length=1)
    claim: HypothesisClaim | None = None

    @field_validator("hypothesis", "motivation", "proposed_method")
    @classmethod
    def _required_text(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("assumptions", "predictions", "failure_conditions", "evidence_references")
    @classmethod
    def _required_items(cls, values: list[str]) -> list[str]:
        return _nonblank_items(values)

    @model_serializer(mode="wrap")
    def _omit_absent_claim(self, handler: Any) -> dict[str, Any]:
        # Records without a claim dump exactly as before, so stored fingerprints still match.
        dumped = handler(self)
        if isinstance(dumped, dict) and dumped.get("claim") is None:
            dumped.pop("claim", None)
        return dumped


class MethodConfig(BaseModel):
    """A named retrieval configuration. Naming it does not execute it."""

    model_config = ConfigDict(extra="forbid")

    name: str
    parameters: dict[str, str | int | float | bool]

    @field_validator("name")
    @classmethod
    def _required_name(cls, value: str) -> str:
        return _nonblank(value)


class ExecutionConstraints(BaseModel):
    """Limits for a future runner. This schema cannot grant network or code execution."""

    model_config = ConfigDict(extra="forbid")

    network_access: bool = False
    code_execution: str = "none"
    live_model: bool = False
    max_queries: int

    @field_validator("network_access", "live_model")
    @classmethod
    def _must_stay_offline(cls, value: bool) -> bool:
        if value is not False:
            raise ValueError("network access and live models are not available")
        return value

    @field_validator("code_execution")
    @classmethod
    def _no_code_execution(cls, value: str) -> str:
        if value != "none":
            raise ValueError("code execution is not available")
        return value

    @field_validator("max_queries")
    @classmethod
    def _query_budget(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("max_queries must be a positive integer")
        return value


class ExperimentSpec(BaseModel):
    """A reproducible plan for comparing two retrieval configurations.

    Validation means the names match implemented datasets, metrics, and
    retrieval modes. It does not run the comparison or certify a result.
    """

    model_config = ConfigDict(extra="forbid")

    hypothesis: str
    objective: str
    dataset_id: str
    split: str
    baseline: MethodConfig
    candidate: MethodConfig
    variables: HypothesisVariables
    metrics: list[str] = Field(min_length=1)
    seed: int
    expected_outputs: list[str] = Field(min_length=1)
    comparison: str
    constraints: ExecutionConstraints
    evidence_references: list[str] = Field(min_length=1)

    @field_validator("hypothesis", "objective", "dataset_id", "split", "comparison")
    @classmethod
    def _required_text(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("metrics", "expected_outputs", "evidence_references")
    @classmethod
    def _required_items(cls, values: list[str]) -> list[str]:
        return _nonblank_items(values)

    @field_validator("seed")
    @classmethod
    def _seed(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("seed must be a non-negative integer")
        return value

    @model_validator(mode="after")
    def _known_capabilities(self) -> "ExperimentSpec":
        from agents.experiment_registry import (
            METHODS,
            METRICS,
            OUTPUTS,
            dataset_max_queries,
            dataset_splits,
        )

        splits = dataset_splits(self.dataset_id)
        if self.split not in splits:
            raise ValueError(f"Unsupported split {self.split}")
        if self.constraints.max_queries > dataset_max_queries(self.dataset_id):
            raise ValueError("max_queries exceeds the registered dataset")
        unknown_metrics = [name for name in self.metrics if name not in METRICS]
        if unknown_metrics:
            raise ValueError(f"Unsupported metric {unknown_metrics[0]}")
        unknown_outputs = [name for name in self.expected_outputs if name not in OUTPUTS]
        if unknown_outputs:
            raise ValueError(f"Unsupported output {unknown_outputs[0]}")
        _validate_method(self.baseline)
        _validate_method(self.candidate)
        if self.baseline.name == self.candidate.name and self.baseline.parameters == self.candidate.parameters:
            raise ValueError("baseline and candidate must differ")
        if self.baseline.name not in METHODS or self.candidate.name not in METHODS:
            raise ValueError("Unsupported method")
        return self


class PhysicsSetting(BaseModel):
    """One proposed input value and its unit. Template validation happens later."""

    model_config = ConfigDict(extra="forbid")

    name: str
    value: int | float
    unit: str

    @field_validator("name", "unit")
    @classmethod
    def _required_text(cls, value: str) -> str:
        return _nonblank(value)


class PhysicsSweep(BaseModel):
    """One proposed parameter range for sensitivity or bounded uncertainty."""

    model_config = ConfigDict(extra="forbid")

    parameter: str
    lower: float
    upper: float
    samples: int
    unit: str

    @field_validator("parameter", "unit")
    @classmethod
    def _required_text(cls, value: str) -> str:
        return _nonblank(value)


class PhysicsComputationPlan(BaseModel):
    """Proposed inputs for one registered physics or algorithm operation.

    The values are proposals read from the question. They are not results or
    expected answers, and the template checks them before anything runs.
    """

    model_config = ConfigDict(extra="forbid")

    operation: str | None
    planned_settings: list[PhysicsSetting] = Field(default_factory=list)
    sensitivity: PhysicsSweep | None = None
    uncertainty: PhysicsSweep | None = None
    unsupported_reason: str | None = None

    @model_validator(mode="after")
    def _operation_or_reason(self) -> "PhysicsComputationPlan":
        if self.operation is None:
            if not isinstance(self.unsupported_reason, str) or not self.unsupported_reason.strip():
                raise ValueError("an unsupported plan needs a reason")
            if self.planned_settings or self.sensitivity or self.uncertainty:
                raise ValueError("an unsupported plan has no inputs")
            return self
        _nonblank(self.operation)
        if self.unsupported_reason is not None or not self.planned_settings:
            raise ValueError("a supported plan needs inputs and no unsupported reason")
        return self


METHOD_PROPOSAL_VERSION = "g1"

MethodCapability = Literal["registered_operation", "registered_retrieval_comparison", "unregistered"]
MethodStatus = Literal["executable", "not_enabled", "specified_not_executed", "proposed", "invalid"]
RecoveryAction = Literal[
    "retrieve_method_evidence",
    "specify_operation_contract",
    "validate_against_baseline",
    "human_review",
    "enable_domain",
    "revise_hypothesis",
]


class MethodRecoveryStep(BaseModel):
    """A next step for a method this run cannot carry out. Recording it does not perform it."""

    model_config = ConfigDict(extra="forbid")

    action: RecoveryAction
    description: str
    requires_human: bool
    executed: Literal[False] = False

    @field_validator("description")
    @classmethod
    def _required_text(cls, value: str) -> str:
        return _nonblank(value)


class MethodProposal(BaseModel):
    """How the hypothesis's method relates to what ARC can run.

    A proposal is never validated or trusted by this record, and an unregistered
    method is never executable: it stays a proposal until a reviewed operation exists.
    """

    model_config = ConfigDict(extra="forbid")

    version: Literal["g1"]
    method: str
    capability: MethodCapability
    operation: str | None = None
    domain: Literal["physics", "computer_science"] | None = None
    status: MethodStatus
    validated: Literal[False] = False
    trusted: Literal[False] = False
    approval_required: bool
    unknowns: list[str] = Field(min_length=1)
    required_evidence: list[str] = Field(min_length=1)
    predictions: list[str] = Field(min_length=1)
    falsification: list[str] = Field(min_length=1)
    assumptions: list[str] = Field(min_length=1)
    baselines: list[str] = Field(default_factory=list)
    validation_requirements: list[str] = Field(min_length=1)
    issues: list[str] = Field(default_factory=list)
    recovery: list[MethodRecoveryStep] = Field(default_factory=list)
    limitations: list[str] = Field(min_length=1)

    @field_validator("method")
    @classmethod
    def _required_text(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator(
        "unknowns",
        "required_evidence",
        "predictions",
        "falsification",
        "assumptions",
        "baselines",
        "validation_requirements",
        "issues",
        "limitations",
    )
    @classmethod
    def _text_lists(cls, values: list[str]) -> list[str]:
        return _nonblank_items(values)

    @model_validator(mode="after")
    def _consistent(self) -> "MethodProposal":
        registered = self.capability == "registered_operation"
        if registered != (self.operation is not None) or registered != (self.domain is not None):
            raise ValueError("only a registered operation names an operation and a domain")
        if (self.status == "invalid") != bool(self.issues):
            raise ValueError("a proposal is invalid exactly when it lists issues")
        allowed = {
            "registered_operation": {"executable", "not_enabled"},
            "registered_retrieval_comparison": {"specified_not_executed"},
            "unregistered": {"proposed"},
        }[self.capability]
        if self.status != "invalid" and self.status not in allowed:
            raise ValueError(f"status {self.status} does not fit capability {self.capability}")
        if self.approval_required == (self.status == "executable"):
            raise ValueError("everything except a registered, enabled operation needs approval")
        if self.status != "executable" and not self.recovery:
            raise ValueError("a method this run cannot carry out needs a recovery path")
        return self


def _validate_method(method: MethodConfig) -> None:
    from agents.experiment_registry import METHODS

    allowed = METHODS.get(method.name)
    if allowed is None:
        raise ValueError(f"Unsupported method {method.name}")
    unknown = [key for key in method.parameters if key not in allowed]
    if unknown:
        raise ValueError(f"Unsupported parameter {unknown[0]}")
    missing = [key for key in allowed if key not in method.parameters]
    if missing:
        raise ValueError(f"Missing parameter {missing[0]}")
    for key, value in method.parameters.items():
        if key == "expand":
            if not isinstance(value, bool):
                raise ValueError("expand must be a boolean")
        elif key in {"bm25_weight", "vector_weight"}:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"{key} must be a non-negative number")
        elif isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
        elif key == "final_k" and value > 20:
            raise ValueError("final_k must be at most 20")
        elif value > 200:
            raise ValueError(f"{key} must be at most 200")

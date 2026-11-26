"""Token-efficiency architecture ( / 77)."""

from efficiency.adaptive_stop import AdaptiveStopDecision, evaluate_adaptive_stop
from efficiency.benchmarks import EfficiencyBenchmarkStub, build_benchmark_stub
from efficiency.cache import ResultCache, fingerprint_payload
from efficiency.context_assembler import AssembledContext, assemble_context
from efficiency.cost_policy import CostModePolicy, resolve_cost_mode_policy
from efficiency.cross_domain_smoke import run_cross_domain_smoke
from efficiency.metrics import collect_efficiency_metrics, measure_efficiency_hardening
from efficiency.prompt_budget import PromptBudget, enforce_prompt_budget, resolve_prompt_budget
from efficiency.quality_at_cost import build_quality_at_cost_report
from efficiency.redundant_calls import CallLedger, detect_redundant_calls
from efficiency.scenario7 import compare_cost_modes
from efficiency.scenarios import run_scenario_suite
from efficiency.task_classes import TASK_CLASS_BY_OPERATION, TaskClass, classify_operation
from efficiency.token_accounting import TokenStageTable, build_token_stage_table

__all__ = [
    "AdaptiveStopDecision",
    "AssembledContext",
    "CallLedger",
    "CostModePolicy",
    "EfficiencyBenchmarkStub",
    "PromptBudget",
    "ResultCache",
    "TASK_CLASS_BY_OPERATION",
    "TaskClass",
    "TokenStageTable",
    "assemble_context",
    "build_benchmark_stub",
    "build_quality_at_cost_report",
    "build_token_stage_table",
    "classify_operation",
    "collect_efficiency_metrics",
    "compare_cost_modes",
    "detect_redundant_calls",
    "enforce_prompt_budget",
    "evaluate_adaptive_stop",
    "fingerprint_payload",
    "measure_efficiency_hardening",
    "resolve_cost_mode_policy",
    "resolve_prompt_budget",
    "run_cross_domain_smoke",
    "run_scenario_suite",
]

"""Constrained verification, bounded kinematics, specifications, and evaluation.

``run_registered_computation`` is the entry point for these registered
operations. Evaluation runs only the fixed constant-acceleration operation.
Independent validation checks that path against hand-derived references.
"""

from science.registry import COMPUTATION_OPERATIONS, run_registered_computation

__all__ = ["COMPUTATION_OPERATIONS", "run_registered_computation"]

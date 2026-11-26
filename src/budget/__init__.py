"""Run budgets (BG-01) and user-edited prices (BG-02).

``budget.manager`` holds the run-budget contract and the enforcement gate that
providers and the tool executor call before every operation; ``budget.pricing``
the price table; ``budget.estimate`` the conservative request-size estimate;
``budget.errors`` the typed refusal. Modules are imported directly so that
providers and tools can depend on ``budget.errors`` alone.
"""

"""Conservative promotion screening. Passing this gate is not proof of profitability."""
from __future__ import annotations

from typing import Any, Mapping

from .models import validate_experiment


DEFAULT_POLICY = {
    "min_out_of_sample_trades": 100,
    "min_out_of_sample_profit_factor": 1.20,
    "min_expectancy_r": 0.05,
    "max_out_of_sample_drawdown_pct": 20.0,
    "require_positive_validation_expectancy": True,
    "require_costs_included": True,
    "require_no_lookahead_passed": True,
    "require_data_leakage_checked": True,
    "require_walk_forward_passed": True,
}


def assess_promotion(
    experiment: Mapping[str, Any],
    policy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return whether an experiment qualifies for independent human review.

    This function never changes a candidate's lifecycle status or activates it.
    """
    result = validate_experiment(experiment)
    rules = dict(DEFAULT_POLICY)
    if policy:
        unknown = set(policy) - set(rules)
        if unknown:
            raise ValueError(f"unknown promotion policy keys: {', '.join(sorted(unknown))}")
        rules.update(policy)

    reasons: list[str] = []
    oos = result["metrics"]["out_of_sample"]
    validation = result["metrics"]["validation"]
    checks = result["quality_checks"]

    if oos["trades"] < int(rules["min_out_of_sample_trades"]):
        reasons.append(
            f"out-of-sample sample too small ({oos['trades']} < {rules['min_out_of_sample_trades']})"
        )
    pf = oos["profit_factor"]
    if pf is None or pf < float(rules["min_out_of_sample_profit_factor"]):
        reasons.append("out-of-sample profit factor is below the required threshold")
    if oos["expectancy_r"] < float(rules["min_expectancy_r"]):
        reasons.append("out-of-sample expectancy is below the required threshold")
    if oos["max_drawdown_pct"] > float(rules["max_out_of_sample_drawdown_pct"]):
        reasons.append("out-of-sample drawdown exceeds the allowed threshold")
    if rules["require_positive_validation_expectancy"] and validation["expectancy_r"] <= 0:
        reasons.append("validation expectancy is not positive")
    if rules["require_costs_included"] and not result["transaction_costs"]["included"]:
        reasons.append("transaction costs were not included")
    if rules["require_no_lookahead_passed"] and not checks["no_lookahead_passed"]:
        reasons.append("no-lookahead checks did not pass")
    if rules["require_data_leakage_checked"] and not checks["data_leakage_checked"]:
        reasons.append("data leakage checks are incomplete")
    if rules["require_walk_forward_passed"] and not checks["walk_forward_passed"]:
        reasons.append("walk-forward validation did not pass")

    return {
        "experiment_id": result["experiment_id"],
        "candidate_id": result["candidate_id"],
        "strategy_id": result["strategy_id"],
        "eligible_for_independent_review": not reasons,
        "reasons": reasons,
        "policy": rules,
        "important": (
            "Eligibility is only a screening result. It does not validate a strategy, "
            "promote it, or authorize live signals."
        ),
    }

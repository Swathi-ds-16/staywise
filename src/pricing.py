"""Transparent rule-based Dynamic Pricing Engine for StayWise AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from src.config import PRICING_STRATEGIES


@dataclass
class PricingRecommendation:
    """Explainable pricing recommendation output."""

    base_price: float
    recommended_price: float
    pct_adjustment: float
    demand_level: str
    strategy: str
    forecasted_demand: float
    historical_avg_demand: float
    occupancy_pct: Optional[float]
    min_price: float
    max_price: float
    max_adjustment_pct: float
    reason: str
    rule_steps: List[str] = field(default_factory=list)


def classify_demand_level(demand_ratio: float) -> str:
    """Classify forecasted demand relative to historical average demand."""
    if demand_ratio < 0.75:
        return "Very Low"
    if demand_ratio < 0.92:
        return "Low"
    if demand_ratio <= 1.08:
        return "Normal"
    if demand_ratio <= 1.25:
        return "High"
    return "Very High"


def compute_dynamic_price(
    base_rate: float,
    forecasted_demand: float,
    historical_avg_demand: float,
    strategy: str = "Balanced",
    min_price: float = 50.0,
    max_price: float = 300.0,
    actual_occupancy_pct: Optional[float] = None,
    max_adjustment_pct: Optional[float] = None,
) -> PricingRecommendation:
    """Compute a transparent, rule-based room price recommendation.

    Guardrails:
    - Never claims mathematical optimality.
    - Never invents competitor pricing or external local events.
    - Applies occupancy adjustments only when valid user-provided occupancy is supplied.
    """
    if base_rate <= 0:
        raise ValueError("Base room rate must be greater than 0.")
    if forecasted_demand < 0:
        raise ValueError("Forecasted demand cannot be negative.")
    if historical_avg_demand <= 0:
        raise ValueError("Historical average demand must be greater than 0.")
    if min_price <= 0 or max_price <= 0:
        raise ValueError("Minimum and maximum prices must be greater than 0.")
    if min_price > max_price:
        raise ValueError("Minimum price cannot exceed maximum price.")
    if strategy not in PRICING_STRATEGIES:
        raise ValueError(f"Unknown pricing strategy '{strategy}'. Choose from {list(PRICING_STRATEGIES)}.")
    if actual_occupancy_pct is not None and not (0.0 <= actual_occupancy_pct <= 100.0):
        raise ValueError("Actual occupancy percentage must be between 0% and 100%.")

    strat_cfg = PRICING_STRATEGIES[strategy]
    multiplier = strat_cfg["multiplier"]
    cap_pct = float(max_adjustment_pct) if max_adjustment_pct is not None else float(strat_cfg["default_max_adj_pct"])
    if cap_pct < 0 or cap_pct > 80:
        raise ValueError("Maximum price adjustment limit must be between 0% and 80%.")

    demand_ratio = forecasted_demand / historical_avg_demand
    demand_level = classify_demand_level(demand_ratio)

    # Rule 1: Demand deviation adjustment (centered at 1.0 -> 0%)
    raw_demand_delta_pct = (demand_ratio - 1.0) * 35.0
    demand_component_pct = raw_demand_delta_pct * multiplier

    rule_steps: List[str] = [
        (
            f"Demand Comparison: Forecasted demand ({forecasted_demand:.1f} bookings/day) vs. "
            f"historical average ({historical_avg_demand:.1f} bookings/day) gives a ratio of "
            f"{demand_ratio:.2f}x -> classified as '{demand_level}'."
        ),
        (
            f"Strategy Scaling ({strategy}, {multiplier:.2f}x): Base demand signal "
            f"({raw_demand_delta_pct:+.1f}%) scaled to {demand_component_pct:+.1f}%."
        ),
    ]

    # Rule 2: Optional occupancy adjustment ONLY when valid inventory occupancy is available
    occ_component_pct = 0.0
    if actual_occupancy_pct is not None:
        if actual_occupancy_pct >= 85.0:
            occ_component_pct = 8.0 * multiplier
        elif actual_occupancy_pct >= 70.0:
            occ_component_pct = 3.5 * multiplier
        elif actual_occupancy_pct < 40.0:
            occ_component_pct = -7.0 * multiplier
        elif actual_occupancy_pct < 55.0:
            occ_component_pct = -3.0 * multiplier
        rule_steps.append(
            f"Inventory Occupancy Modifier: Supplied occupancy is {actual_occupancy_pct:.1f}%, "
            f"contributing {occ_component_pct:+.1f}%."
        )
    else:
        rule_steps.append(
            "Inventory Occupancy Modifier: Not applied (no valid inventory/rooms-sold data supplied for this context)."
        )

    unclamped_pct = demand_component_pct + occ_component_pct
    clamped_pct = max(-cap_pct, min(cap_pct, unclamped_pct))
    if abs(clamped_pct - unclamped_pct) > 1e-6:
        rule_steps.append(
            f"Adjustment Guardrail: Unclamped change ({unclamped_pct:+.1f}%) capped to configured limit (±{cap_pct:.1f}%)."
        )

    raw_price = base_rate * (1.0 + clamped_pct / 100.0)
    bounded_price = max(min_price, min(max_price, raw_price))
    if abs(bounded_price - raw_price) > 1e-6:
        rule_steps.append(
            f"Price Floor/Ceiling Guardrail: Calculated rate (${raw_price:.2f}) bounded within "
            f"[${min_price:.2f}, ${max_price:.2f}] -> ${bounded_price:.2f}."
        )

    final_price = round(bounded_price, 2)
    final_pct_adj = round(((final_price - base_rate) / base_rate) * 100.0, 2)

    direction = (
        "increase"
        if final_pct_adj > 0.2
        else ("decrease" if final_pct_adj < -0.2 else "hold steady")
    )
    occ_note = (
        f" and {actual_occupancy_pct:.1f}% logged occupancy"
        if actual_occupancy_pct is not None
        else ""
    )
    reason = (
        f"Recommend to {direction} rate by {final_pct_adj:+.1f}% (${base_rate:.2f} -> ${final_price:.2f}) "
        f"under the {strategy} strategy due to {demand_level} forecasted demand "
        f"({forecasted_demand:.1f} vs {historical_avg_demand:.1f} historical avg){occ_note}."
    )

    return PricingRecommendation(
        base_price=round(base_rate, 2),
        recommended_price=final_price,
        pct_adjustment=final_pct_adj,
        demand_level=demand_level,
        strategy=strategy,
        forecasted_demand=round(forecasted_demand, 1),
        historical_avg_demand=round(historical_avg_demand, 1),
        occupancy_pct=round(actual_occupancy_pct, 2) if actual_occupancy_pct is not None else None,
        min_price=round(min_price, 2),
        max_price=round(max_price, 2),
        max_adjustment_pct=round(cap_pct, 1),
        reason=reason,
        rule_steps=rule_steps,
    )

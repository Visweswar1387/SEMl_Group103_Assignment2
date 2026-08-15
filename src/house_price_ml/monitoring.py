"""PSI drift detection and shadow-deployment helpers."""

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from house_price_ml.logging_config import get_logger

logger = get_logger(__name__)

# PSI thresholds.
PSI_MINOR = 0.10
PSI_MAJOR = 0.25


def population_stability_index(
    baseline: Iterable[float],
    current: Iterable[float],
    n_bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """Return PSI between a baseline and current sample."""
    baseline = np.asarray(list(baseline), dtype=float)
    current = np.asarray(list(current), dtype=float)
    baseline = baseline[~np.isnan(baseline)]
    current = current[~np.isnan(current)]

    if baseline.size == 0 or current.size == 0:
        raise ValueError("PSI needs a non-empty baseline and current sample")

    # Quantile edges from the baseline; np.unique guards against ties producing
    # duplicate edges, which would create zero-width bins.
    quantiles = np.linspace(0, 100, n_bins + 1)
    edges = np.unique(np.percentile(baseline, quantiles))
    if edges.size < 2:
        # A constant baseline cannot drift in distribution terms.
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    baseline_counts, _ = np.histogram(baseline, bins=edges)
    current_counts, _ = np.histogram(current, bins=edges)

    baseline_pct = np.maximum(baseline_counts / baseline.size, epsilon)
    current_pct = np.maximum(current_counts / current.size, epsilon)

    return float(
        np.sum((current_pct - baseline_pct) * np.log(current_pct / baseline_pct))
    )


def classify_psi(value: float) -> str:
    """Turn a PSI number into the label we act on."""
    if value < PSI_MINOR:
        return "stable"
    if value < PSI_MAJOR:
        return "moderate drift"
    return "major drift"


def drift_report(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    columns: Optional[Iterable[str]] = None,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Return PSI for shared numeric columns, sorted by drift."""
    if columns is None:
        columns = [
            c
            for c in baseline_df.columns
            if c in current_df.columns and pd.api.types.is_numeric_dtype(baseline_df[c])
        ]

    rows: List[Dict] = []
    for column in columns:
        try:
            psi = population_stability_index(
                baseline_df[column], current_df[column], n_bins=n_bins
            )
        except ValueError as exc:
            logger.warning("Skipping PSI for %s: %s", column, exc)
            continue
        rows.append(
            {
                "feature": column,
                "psi": psi,
                "verdict": classify_psi(psi),
                "baseline_mean": float(baseline_df[column].mean()),
                "current_mean": float(current_df[column].mean()),
            }
        )

    report = (
        pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    )

    n_drifting = int((report["psi"] >= PSI_MINOR).sum()) if not report.empty else 0
    if n_drifting:
        logger.warning("Drift detected in %d feature(s)", n_drifting)
    else:
        logger.info("No meaningful drift across %d features", len(report))
    return report


@dataclass
class ShadowDeployment:
    """Compare a candidate model with the live model without serving it."""

    live_model: object
    candidate_model: object
    live_predictions: List[float] = field(default_factory=list)
    candidate_predictions: List[float] = field(default_factory=list)

    def handle(self, payload: Dict) -> float:
        """Serve one request. Returns the live prediction only."""
        live_value = float(self.live_model.predict_one(payload))
        self.live_predictions.append(live_value)

        # Candidate failures do not affect the live response.
        try:
            candidate_value = float(self.candidate_model.predict_one(payload))
            self.candidate_predictions.append(candidate_value)
        except Exception as exc:  # noqa: BLE001 - shadow path must not break live
            logger.error("Shadow model failed on a request: %s", exc)
            self.candidate_predictions.append(float("nan"))

        return live_value

    def comparison(self) -> Dict:
        """Summarise how far the candidate strayed from the live model."""
        live = np.asarray(self.live_predictions, dtype=float)
        candidate = np.asarray(self.candidate_predictions, dtype=float)
        valid = ~np.isnan(candidate)

        if not valid.any():
            return {"n_requests": int(live.size), "candidate_failures": int(live.size)}

        diff = candidate[valid] - live[valid]
        relative = 100 * np.abs(diff) / np.maximum(np.abs(live[valid]), 1.0)

        return {
            "n_requests": int(live.size),
            "candidate_failures": int((~valid).sum()),
            "mean_absolute_difference": float(np.mean(np.abs(diff))),
            "median_absolute_difference": float(np.median(np.abs(diff))),
            "mean_relative_difference_percent": float(np.mean(relative)),
            "max_absolute_difference": float(np.max(np.abs(diff))),
            "agreement_within_10_percent": float(np.mean(relative <= 10) * 100),
        }

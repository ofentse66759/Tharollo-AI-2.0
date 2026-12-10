"""Aggregated historical response-time context; no live student monitoring."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

from .similarity import dataset_path


def historical_response_summary() -> dict[str, Any]:
    path = dataset_path()
    frame = pd.read_csv(path, low_memory=False)
    required = {"Table", "Validation_Status", "Response_Delay_Days_Reported", "Event_Year"}
    if not required.issubset(frame.columns):
        raise ValueError("The historical dataset is missing response-time fields.")

    # Response delays are recorded on stakeholder-response rows, not grievance rows.
    observed = frame.loc[
        frame["Table"].eq("Stakeholder_Responses") & frame["Validation_Status"].eq("Quote verified")
    ].copy()
    observed["Response_Delay_Days_Reported"] = pd.to_numeric(
        observed["Response_Delay_Days_Reported"], errors="coerce"
    )
    observed["Event_Year"] = pd.to_numeric(observed["Event_Year"], errors="coerce")
    observed = observed.loc[observed["Response_Delay_Days_Reported"].ge(0)]
    if observed.empty:
        return {
            "label": "Historical research context",
            "observations": 0,
            "median_reported_response_days": None,
            "by_year": [],
        }

    by_year = []
    for year, group in observed.dropna(subset=["Event_Year"]).groupby("Event_Year"):
        by_year.append(
            {
                "year": int(year),
                "observations": int(group["Response_Delay_Days_Reported"].count()),
                "median_reported_response_days": round(
                    float(group["Response_Delay_Days_Reported"].median()), 1
                ),
            }
        )
    return {
        "label": "Historical research context",
        "observations": int(observed["Response_Delay_Days_Reported"].count()),
        "median_reported_response_days": round(
            float(observed["Response_Delay_Days_Reported"].median()), 1
        ),
        "by_year": sorted(by_year, key=lambda item: item["year"]),
        "source_file": path.name,
        "limitations": "Quote-verified historical reports with explicitly reported response delays only; imputed values are excluded. Coverage is incomplete and does not show whether a response prevented protest or predict future events. This is separate from browser-stored demonstration cases.",
    }

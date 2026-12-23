"""Holm and Bonferroni corrections across a whole results table."""

from __future__ import annotations

import pandas as pd
from statsmodels.stats.multitest import multipletests


def add_corrections(table: pd.DataFrame, p_col: str = "p_value", alpha: float = 0.05) -> pd.DataFrame:
    """Add p_holm, p_bonferroni, significant_holm and significant_bonferroni.

    Corrects across every row with a non-empty `p_col`; reference rows (empty p)
    stay empty. Call it on the whole merged table, never only on the rows just
    computed, so the number of comparisons doesn't depend on which models ran.
    """
    if p_col not in table.columns:
        raise ValueError(f"table has no {p_col!r} column.")
    out = table.copy()
    has_p = out[p_col].notna()

    for method, name in (("holm", "holm"), ("bonferroni", "bonferroni")):
        corrected = pd.Series(float("nan"), index=out.index)
        significant = pd.Series(pd.NA, index=out.index, dtype="boolean")
        if has_p.any():
            _, adjusted, _, _ = multipletests(out.loc[has_p, p_col].astype(float), method=method)
            corrected[has_p] = adjusted
            significant[has_p] = adjusted < alpha
        out[f"p_{name}"] = corrected
        out[f"significant_{name}"] = significant
    return out

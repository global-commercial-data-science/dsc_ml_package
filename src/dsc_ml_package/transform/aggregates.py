"""Group-level aggregate features learned on training data."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ..core.base import DSCTransformer
from ..core.catalog import register_component
from ..schema import ensure_list, is_numeric, resolve_columns


@register_component("group_aggregates", "transformer")
class GroupAggregates(DSCTransformer):
    """Append per-group statistics (``stats``: mean, std, min, max, median, count…) of ``columns`` by ``by``."""

    def __init__(self, by: Any = None, columns: Any = None, stats: tuple = ("mean",), prefix: str | None = None):
        self.by = by
        self.columns = columns
        self.stats = stats
        self.prefix = prefix

    def _fit(self, X, y=None):
        self.by_ = [b for b in ensure_list(self.by) if b in X.columns]
        if not self.by_:
            raise ValueError("group_aggregates needs by=<column(s)>")
        cols = [c for c in resolve_columns(X, self.columns if self.columns is not None else "numeric")
                if c not in self.by_ and is_numeric(X[c])]
        agg = X.groupby(self.by_, dropna=False)[cols].agg(list(self.stats))
        pre = self.prefix or "_".join(map(str, self.by_))
        agg.columns = [f"{pre}__{c}_{s}" for c, s in agg.columns]
        self.table_ = agg

    def _transform(self, X):
        merged = X[self.by_].merge(self.table_, left_on=self.by_, right_index=True, how="left")
        new = merged[self.table_.columns]
        new.index = X.index
        return pd.concat([X, new], axis=1)

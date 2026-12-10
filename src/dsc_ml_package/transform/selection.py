"""Feature selection. Numeric columns are evaluated; anything else passes through untouched."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..core.base import DSCTransformer
from ..core.catalog import register_component
from ..core.logging import get_logger
from ..schema import is_categorical_like, is_numeric, resolve_columns

log = get_logger("transform.selection")


def is_classification_target(y: Any) -> bool:
    if isinstance(y, pd.DataFrame):
        return True
    s = pd.Series(np.asarray(y).ravel())
    return not is_numeric(s) or s.nunique() <= 20 and bool(np.all(np.mod(s.dropna().astype(float), 1) == 0))


def _numeric(X: pd.DataFrame, selector: Any) -> list:
    return [c for c in resolve_columns(X, selector) if is_numeric(X[c])]


def _filled(X: pd.DataFrame, cols: list) -> pd.DataFrame:
    d = X[cols].astype(float)
    return d.fillna(d.median()).fillna(0.0)


def _y1d(y: Any) -> np.ndarray:
    if isinstance(y, pd.DataFrame):
        return y.to_numpy()
    return np.asarray(y).ravel()


def default_selector_model(name: Any, classification: bool, random_state: int = 0) -> Any:
    from sklearn.base import clone

    if not isinstance(name, str):
        return clone(name)
    from ..core.deps import is_available

    if name == "lightgbm" and is_available("lightgbm"):
        import lightgbm as lgb

        return (lgb.LGBMClassifier if classification else lgb.LGBMRegressor)(n_estimators=200, verbose=-1, random_state=random_state)
    from sklearn import ensemble

    if name == "extra_trees":
        return (ensemble.ExtraTreesClassifier if classification else ensemble.ExtraTreesRegressor)(n_estimators=200, random_state=random_state, n_jobs=-1)
    if name == "linear":
        from sklearn import linear_model

        return linear_model.LogisticRegression(max_iter=2000) if classification else linear_model.Ridge()
    return (ensemble.RandomForestClassifier if classification else ensemble.RandomForestRegressor)(n_estimators=200, random_state=random_state, n_jobs=-1)


class _Selector(DSCTransformer):
    supervised = False

    def _select_drop(self, X: pd.DataFrame, y: Any) -> list:  # pragma: no cover - abstract
        raise NotImplementedError

    def _fit(self, X, y=None):
        if self.supervised and y is None:
            log.info("%s needs a target; passing all features through", type(self).__name__)
            self.columns_to_drop_ = []
            return
        self.columns_to_drop_ = list(self._select_drop(X, y))
        if self.columns_to_drop_:
            log.info("%s dropped %d feature(s)", type(self).__name__, len(self.columns_to_drop_))

    def _transform(self, X):
        return X.drop(columns=[c for c in self.columns_to_drop_ if c in X.columns])


def _cramers_v(a: pd.Series, b: pd.Series) -> float:
    tab = pd.crosstab(a, b)
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return 0.0
    from scipy.stats import chi2_contingency

    chi2 = chi2_contingency(tab, correction=False)[0]
    n = tab.to_numpy().sum()
    return float(np.sqrt(chi2 / (n * (min(tab.shape) - 1))))


@register_component("drop_correlated", "transformer")
class DropCorrelated(_Selector):
    """Drop one of each highly associated pair.

    ``method``: pearson | spearman | kendall | cramers_v (categorical) | vif.
    ``keep``: first | higher_target_assoc.
    """

    def __init__(self, method: str = "pearson", threshold: float = 0.95, keep: str = "first", columns: Any = None):
        self.method = method
        self.threshold = threshold
        self.keep = keep
        self.columns = columns

    def _target_assoc(self, X, cols, y) -> dict:
        if y is None or isinstance(y, pd.DataFrame):
            return {}
        yy = pd.Series(_y1d(y), index=X.index)
        if not is_numeric(yy):
            yy = yy.astype("category").cat.codes.astype(float)
        return {c: abs(X[c].astype(float).corr(yy, method="spearman")) if is_numeric(X[c]) else 0.0 for c in cols}

    def _select_drop(self, X, y):
        if self.method == "vif":
            return self._vif(X)
        if self.method == "cramers_v":
            cols = [c for c in resolve_columns(X, self.columns) if is_categorical_like(X[c])]
            mat = pd.DataFrame(0.0, index=cols, columns=cols)
            for i, a in enumerate(cols):
                for b in cols[i + 1:]:
                    mat.loc[a, b] = mat.loc[b, a] = _cramers_v(X[a].astype(str), X[b].astype(str))
        else:
            cols = [c for c in _numeric(X, self.columns) if X[c].nunique() > 1]
            mat = X[cols].astype(float).corr(method=self.method).abs()
        assoc = self._target_assoc(X, cols, y) if self.keep == "higher_target_assoc" else {}
        drop: list = []
        for i, a in enumerate(cols):
            if a in drop:
                continue
            for b in cols[i + 1:]:
                if b in drop or not (mat.loc[a, b] > self.threshold):
                    continue
                loser = b
                if assoc and assoc.get(b, 0) > assoc.get(a, 0):
                    loser = a
                drop.append(loser)
                if loser == a:
                    break
        return drop

    def _vif(self, X):
        cols = [c for c in _numeric(X, self.columns) if X[c].nunique() > 1]
        data = _filled(X, cols)
        drop: list = []
        while len(cols) > 2:
            arr = data[cols].to_numpy(dtype=float)
            arr = (arr - arr.mean(0)) / (arr.std(0) + 1e-12)
            vif_values = []
            for j in range(arr.shape[1]):  # VIF_j = 1 / (1 - R^2 of column j on the others)
                others = np.delete(arr, j, axis=1)
                coef, *_ = np.linalg.lstsq(others, arr[:, j], rcond=None)
                resid = arr[:, j] - others @ coef
                r2 = 1 - resid.var() / (arr[:, j].var() + 1e-12)
                vif_values.append(np.inf if r2 >= 1 - 1e-10 else 1 / (1 - r2))
            vif = pd.Series(vif_values, index=cols)
            worst = vif.idxmax()
            if vif[worst] <= self.threshold:
                break
            drop.append(worst)
            cols.remove(worst)
        return drop


@register_component("variance_threshold", "transformer")
class VarianceThresholdSelect(_Selector):
    """Drop numeric features with variance <= ``threshold``."""

    def __init__(self, threshold: float = 0.0, columns: Any = None):
        self.threshold = threshold
        self.columns = columns

    def _select_drop(self, X, y):
        cols = _numeric(X, self.columns)
        var = X[cols].astype(float).var()
        return var[var.fillna(0) <= self.threshold].index.tolist()


@register_component("univariate", "transformer")
class Univariate(_Selector):
    """Keep the top ``k`` (or ``percentile``) numeric features by ``score``: mutual_info | f_test | chi2."""

    supervised = True

    def __init__(self, score: str = "mutual_info", k: int | None = 50, percentile: float | None = None,
                 columns: Any = None, random_state: int = 0):
        self.score = score
        self.k = k
        self.percentile = percentile
        self.columns = columns
        self.random_state = random_state

    def _select_drop(self, X, y):
        from sklearn import feature_selection as fs

        cols = _numeric(X, self.columns)
        if not cols:
            return []
        data = _filled(X, cols)
        clf = is_classification_target(y)
        yy = _y1d(y)
        if yy.ndim == 2:
            yy = yy.argmax(axis=1) if clf else yy[:, 0]
        if self.score == "mutual_info":
            fn = fs.mutual_info_classif if clf else fs.mutual_info_regression
            scores = fn(data, yy, random_state=self.random_state)
        elif self.score == "f_test":
            scores = (fs.f_classif if clf else fs.f_regression)(data, yy)[0]
        elif self.score == "chi2":
            scores = fs.chi2(data - data.min(), yy)[0]
        else:
            raise ValueError(f"Unknown score '{self.score}'")
        s = pd.Series(np.nan_to_num(scores), index=cols).sort_values(ascending=False)
        n_keep = int(np.ceil(len(cols) * self.percentile / 100)) if self.percentile else min(self.k or len(cols), len(cols))
        return s.index[n_keep:].tolist()


@register_component("model_based", "transformer")
class ModelBased(_Selector):
    """Keep features whose model importance >= ``threshold`` (``median``, ``mean``, a float), optionally capped at ``max_features``."""

    supervised = True

    def __init__(self, estimator: Any = "random_forest", threshold: Any = "median", max_features: int | None = None,
                 columns: Any = None, random_state: int = 0):
        self.estimator = estimator
        self.threshold = threshold
        self.max_features = max_features
        self.columns = columns
        self.random_state = random_state

    def _select_drop(self, X, y):
        from sklearn.feature_selection import SelectFromModel

        cols = _numeric(X, self.columns)
        if not cols:
            return []
        est_name = self.estimator
        if isinstance(y, pd.DataFrame) and est_name == "lightgbm":
            est_name = "random_forest"
        est = default_selector_model(est_name, is_classification_target(y), self.random_state)
        sel = SelectFromModel(est, threshold=self.threshold, max_features=self.max_features).fit(_filled(X, cols), _y1d(y))
        keep = set(np.asarray(cols)[sel.get_support()])
        return [c for c in cols if c not in keep]


@register_component("rfe", "transformer")
class RFESelect(_Selector):
    """Recursive feature elimination (RFECV when ``cv`` is set)."""

    supervised = True

    def __init__(self, estimator: Any = "random_forest", n_features: int | None = None, cv: int | None = None,
                 step: Any = 1, scoring: str | None = None, columns: Any = None, random_state: int = 0):
        self.estimator = estimator
        self.n_features = n_features
        self.cv = cv
        self.step = step
        self.scoring = scoring
        self.columns = columns
        self.random_state = random_state

    def _select_drop(self, X, y):
        from sklearn.feature_selection import RFE, RFECV

        cols = _numeric(X, self.columns)
        if len(cols) < 2:
            return []
        est = default_selector_model(self.estimator, is_classification_target(y), self.random_state)
        if self.cv:
            sel = RFECV(est, step=self.step, cv=self.cv, scoring=self.scoring)
        else:
            sel = RFE(est, n_features_to_select=self.n_features, step=self.step)
        sel.fit(_filled(X, cols), _y1d(y))
        return [c for c, keep in zip(cols, sel.get_support()) if not keep]


@register_component("sequential", "transformer")
class SequentialSelect(_Selector):
    """Forward or backward sequential feature selection."""

    supervised = True

    def __init__(self, estimator: Any = "linear", direction: str = "forward", n_features: Any = "auto",
                 scoring: str | None = None, cv: int = 3, columns: Any = None, random_state: int = 0):
        self.estimator = estimator
        self.direction = direction
        self.n_features = n_features
        self.scoring = scoring
        self.cv = cv
        self.columns = columns
        self.random_state = random_state

    def _select_drop(self, X, y):
        from sklearn.feature_selection import SequentialFeatureSelector

        cols = _numeric(X, self.columns)
        if len(cols) < 2:
            return []
        est = default_selector_model(self.estimator, is_classification_target(y), self.random_state)
        tol = None if self.n_features != "auto" else 1e-4
        sel = SequentialFeatureSelector(est, n_features_to_select=self.n_features, direction=self.direction,
                                        scoring=self.scoring, cv=self.cv, tol=tol)
        sel.fit(_filled(X, cols), _y1d(y))
        return [c for c, keep in zip(cols, sel.get_support()) if not keep]


@register_component("permutation", "transformer")
class PermutationSelect(_Selector):
    """Drop features whose permutation importance (on a validation split) is <= ``threshold``."""

    supervised = True

    def __init__(self, estimator: Any = "random_forest", n_repeats: int = 5, threshold: float = 0.0,
                 validation_size: float = 0.25, columns: Any = None, random_state: int = 0):
        self.estimator = estimator
        self.n_repeats = n_repeats
        self.threshold = threshold
        self.validation_size = validation_size
        self.columns = columns
        self.random_state = random_state

    def _select_drop(self, X, y):
        from sklearn.inspection import permutation_importance
        from sklearn.model_selection import train_test_split

        cols = _numeric(X, self.columns)
        if len(cols) < 2:
            return []
        data, yy = _filled(X, cols), _y1d(y)
        Xtr, Xva, ytr, yva = train_test_split(data, yy, test_size=self.validation_size, random_state=self.random_state)
        est = default_selector_model(self.estimator, is_classification_target(y), self.random_state).fit(Xtr, ytr)
        imp = permutation_importance(est, Xva, yva, n_repeats=self.n_repeats, random_state=self.random_state)
        return [c for c, m in zip(cols, imp.importances_mean) if m <= self.threshold]


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population stability index between two numeric samples (quantile bins of ``expected``)."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected, actual = expected[~np.isnan(expected)], actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return float("nan")
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


@register_component("stability", "transformer")
class StabilitySelect(_Selector):
    """Drop numeric features whose PSI between the first and second half of training rows exceeds ``max_psi``."""

    def __init__(self, max_psi: float = 0.25, order_by: Any = None, columns: Any = None):
        self.max_psi = max_psi
        self.order_by = order_by
        self.columns = columns

    def _select_drop(self, X, y):
        data = X.sort_values(self.order_by) if self.order_by in X.columns else X
        half = len(data) // 2
        cols = _numeric(data, self.columns)
        return [c for c in cols if psi(data[c].iloc[:half], data[c].iloc[half:]) > self.max_psi]

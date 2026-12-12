"""Layer-wise linear probing and cross-dataset probe evaluation."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class ProbeMetrics:
    """Evaluation metrics for a binary linear probe on one test set."""

    accuracy: float | None
    f1: float | None
    auc_roc: float | None
    n: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LayerProbe:
    """A fitted binary linear probe at a single transformer layer."""

    layer: int
    estimator: Any

    @property
    def direction(self) -> np.ndarray:
        """Unit normal vector of the learned decision hyperplane (in input feature space)."""
        if isinstance(self.estimator, Pipeline):
            clf = self.estimator.named_steps["clf"]
            scaler = self.estimator.named_steps["scaler"]
            w = clf.coef_[0] / np.where(scaler.scale_ > 1e-12, scaler.scale_, 1.0)
        else:
            w = self.estimator.coef_[0]
        w = np.asarray(w, dtype=np.float64)
        norm = float(np.linalg.norm(w))
        return w / norm if norm > 1e-12 else w

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.estimator.predict(np.asarray(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.estimator.predict_proba(np.asarray(X))[:, 1]

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> ProbeMetrics:
        X_arr = np.asarray(X)
        y_arr = np.asarray(y)
        if len(X_arr) == 0 or len(np.unique(y_arr)) < 2:
            return ProbeMetrics(accuracy=None, f1=None, auc_roc=None, n=int(len(X_arr)))
        y_pred = self.predict(X_arr)
        y_prob = self.predict_proba(X_arr)
        try:
            auc: float | None = float(roc_auc_score(y_arr, y_prob))
        except ValueError:
            auc = None
        return ProbeMetrics(
            accuracy=float(accuracy_score(y_arr, y_pred)),
            f1=float(f1_score(y_arr, y_pred, zero_division=0)),
            auc_roc=auc,
            n=int(len(X_arr)),
        )


def fit_layer_probes(
    activations_by_layer: Mapping[int, tuple[np.ndarray, np.ndarray]],
    *,
    C: float = 1.0,
    max_iter: int = 1000,
    solver: str = "lbfgs",
    standardize: bool = False,
) -> dict[int, LayerProbe]:
    """Fit one :class:`LayerProbe` per layer given ``{layer: (X_train, y_train)}``."""
    lr_params = inspect.signature(LogisticRegression.__init__).parameters
    reg_kwargs: dict[str, Any] = (
        {"alpha": 1.0 / C} if "alpha" in lr_params else {"C": C}
    )
    probes: dict[int, LayerProbe] = {}
    for layer, (X, y) in sorted(activations_by_layer.items()):
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y)
        if len(X_arr) == 0 or len(np.unique(y_arr)) < 2:
            continue
        clf = LogisticRegression(max_iter=max_iter, solver=solver, **reg_kwargs)
        estimator: Any = (
            Pipeline([("scaler", StandardScaler()), ("clf", clf)]) if standardize else clf
        )
        estimator.fit(X_arr, y_arr)
        probes[int(layer)] = LayerProbe(layer=int(layer), estimator=estimator)
    return probes


def evaluate_layer_probes(
    probes: Mapping[int, LayerProbe],
    test_by_layer: Mapping[int, tuple[np.ndarray, np.ndarray]],
) -> dict[int, ProbeMetrics]:
    """Evaluate fitted per-layer probes on a matching ``{layer: (X_test, y_test)}`` dict."""
    results: dict[int, ProbeMetrics] = {}
    for layer, probe in sorted(probes.items()):
        if layer not in test_by_layer:
            continue
        X_test, y_test = test_by_layer[layer]
        results[layer] = probe.evaluate(X_test, y_test)
    return results


def cross_evaluate_probes(
    probes_by_name: Mapping[str, Mapping[int, LayerProbe]],
    tests_by_name: Mapping[str, Mapping[int, tuple[np.ndarray, np.ndarray]]],
) -> dict[int, dict[str, dict[str, ProbeMetrics]]]:
    """Cross-evaluate multiple named probe suites against multiple named test sets.

    Returns:
        Nested mapping ``results[layer][probe_name][test_name] -> ProbeMetrics``.
    """
    all_layers = sorted(
        {layer for probe_map in probes_by_name.values() for layer in probe_map}
    )
    out: dict[int, dict[str, dict[str, ProbeMetrics]]] = {}
    for layer in all_layers:
        layer_table: dict[str, dict[str, ProbeMetrics]] = {}
        for probe_name, probe_map in probes_by_name.items():
            probe = probe_map.get(layer)
            if probe is None:
                continue
            per_test: dict[str, ProbeMetrics] = {}
            for test_name, test_map in tests_by_name.items():
                if layer not in test_map:
                    per_test[test_name] = ProbeMetrics(None, None, None, 0)
                else:
                    X_test, y_test = test_map[layer]
                    per_test[test_name] = probe.evaluate(X_test, y_test)
            layer_table[probe_name] = per_test
        out[layer] = layer_table
    return out

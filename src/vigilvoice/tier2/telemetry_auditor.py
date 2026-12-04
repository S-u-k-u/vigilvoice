"""IsolationForest behavioral and acoustic telemetry anomaly auditor."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.ensemble._iforest import _average_path_length

from vigilvoice.models.events import AudioTelemetry
from vigilvoice.tier2.corpus import generate_benign_telemetry_samples

_FEATURE_NAMES: tuple[str, ...] = (
    "asr_confidence",
    "agent_talk_ratio",
    "interruption_count",
    "turn_latency_ms",
    "sentiment_score",
    "sentiment_delta",
)


@dataclass(frozen=True)
class TelemetryRiskResult:
    """Calibrated [0, 1] behavioral anomaly score with deviated telemetry dimensions."""

    anomaly_score: float
    deviating_dimensions: list[str]
    latency_us: float


@dataclass(frozen=True)
class _CompiledIsoTree:
    """Lightweight tuple representation of a fitted IsolationTree for microsecond inference."""

    children_left: tuple[int, ...]
    children_right: tuple[int, ...]
    feature: tuple[int, ...]
    threshold: tuple[float, ...]
    leaf_path_len: tuple[float, ...]
    feature_map: tuple[int, ...]


def _compile_tree(
    estimator: object,
    feature_indices: np.ndarray,
) -> _CompiledIsoTree:
    tree = estimator.tree_  # type: ignore[attr-defined]
    n_nodes = tree.node_count
    children_left = tuple(int(x) for x in tree.children_left)
    children_right = tuple(int(x) for x in tree.children_right)
    feature = tuple(int(x) for x in tree.feature)
    threshold = tuple(float(x) for x in tree.threshold)
    n_samples = tree.n_node_samples

    depths = [0] * n_nodes
    stack = [(0, 0)]
    while stack:
        node_id, depth = stack.pop()
        depths[node_id] = depth
        left = children_left[node_id]
        right = children_right[node_id]
        if left != right:
            stack.append((left, depth + 1))
            stack.append((right, depth + 1))

    c_vals = _average_path_length(n_samples)
    leaf_path_len = tuple(float(depths[i] + c_vals[i]) for i in range(n_nodes))
    return _CompiledIsoTree(
        children_left=children_left,
        children_right=children_right,
        feature=feature,
        threshold=threshold,
        leaf_path_len=leaf_path_len,
        feature_map=tuple(int(f) for f in feature_indices),
    )


def _telemetry_to_tuple(
    telemetry: AudioTelemetry, prev_sentiment: float | None
) -> tuple[float, float, float, float, float, float]:
    sentiment_delta = (
        0.0 if prev_sentiment is None else float(telemetry.sentiment_score - prev_sentiment)
    )
    return (
        float(telemetry.asr_confidence),
        float(telemetry.agent_talk_ratio),
        float(telemetry.interruption_count),
        float(telemetry.turn_latency_ms),
        float(telemetry.sentiment_score),
        sentiment_delta,
    )


class TelemetryAnomalyAuditor:
    """Detects anomalous conversational cadence/sentiment dynamics via IsolationForest."""

    def __init__(self, seed: int = 42) -> None:
        self._seed = seed
        self._forest = IsolationForest(
            n_estimators=100,
            contamination=0.03,
            random_state=seed,
        )
        self._center: float = 0.0
        self._steepness: float = 20.0
        self._feat_mean: tuple[float, ...] | None = None
        self._feat_std: tuple[float, ...] | None = None
        self._compiled_trees: tuple[_CompiledIsoTree, ...] = ()
        self._c_norm: float = 1.0
        self._offset: float = -0.5

    @classmethod
    def train_default(cls, n_samples: int = 600, seed: int = 42) -> TelemetryAnomalyAuditor:
        """Train IsolationForest on generated benign telemetry samples."""
        auditor = cls(seed=seed)
        samples = generate_benign_telemetry_samples(n=n_samples, seed=seed)
        auditor.fit(samples)
        return auditor

    def fit(self, samples: list[tuple[AudioTelemetry, float]]) -> None:
        """Fit IsolationForest and calibrate sigmoid mapping against held-out benign p5."""
        if len(samples) < 40:
            raise ValueError("TelemetryAnomalyAuditor requires at least 40 benign samples.")

        matrix = np.array(
            [_telemetry_to_tuple(tel, prev) for tel, prev in samples],
            dtype=np.float64,
        )
        split_at = int(len(matrix) * 0.8)
        x_train = matrix[:split_at]
        x_val = matrix[split_at:]

        self._forest.fit(x_train)
        mean_arr = np.mean(x_train, axis=0)
        std_arr = np.maximum(np.std(x_train, axis=0), 1e-4)
        self._feat_mean = tuple(float(v) for v in mean_arr)
        self._feat_std = tuple(float(v) for v in std_arr)

        self._c_norm = float(_average_path_length([self._forest._max_samples])[0])
        self._offset = float(self._forest.offset_)
        self._compiled_trees = tuple(
            _compile_tree(est, feats)
            for est, feats in zip(
                self._forest.estimators_, self._forest.estimators_features_, strict=True
            )
        )

        val_scores = self._forest.decision_function(x_val)
        p5 = float(np.percentile(val_scores, 5))
        score_std = max(float(np.std(val_scores)), 0.03)
        self._steepness = 1.35 / score_std
        self._center = p5 - 0.85 * score_std

    def _fast_decision_function(
        self, vec: tuple[float, float, float, float, float, float]
    ) -> float:
        total_depth = 0.0
        for tree in self._compiled_trees:
            node = 0
            left_arr = tree.children_left
            right_arr = tree.children_right
            feat_arr = tree.feature
            thresh_arr = tree.threshold
            fmap = tree.feature_map
            while True:
                left = left_arr[node]
                right = right_arr[node]
                if left == right:
                    total_depth += tree.leaf_path_len[node]
                    break
                f_idx = fmap[feat_arr[node]]
                node = left if vec[f_idx] <= thresh_arr[node] else right
        mean_depth = total_depth / len(self._compiled_trees)
        return -(2.0 ** (-mean_depth / self._c_norm)) - self._offset

    def score(
        self, telemetry: AudioTelemetry, prev_sentiment: float | None = None
    ) -> TelemetryRiskResult:
        """Return bounded [0, 1] behavioral anomaly score and deviated feature labels."""
        if self._feat_mean is None or self._feat_std is None or not self._compiled_trees:
            raise RuntimeError("TelemetryAnomalyAuditor must be fitted before scoring.")

        start_ns = time.perf_counter_ns()
        vec = _telemetry_to_tuple(telemetry, prev_sentiment)
        raw_score = self._fast_decision_function(vec)

        exponent = max(-40.0, min(40.0, self._steepness * (raw_score - self._center)))
        anomaly_score = float(1.0 / (1.0 + math.exp(exponent)))

        deviations: list[tuple[float, str]] = []
        for idx, name in enumerate(_FEATURE_NAMES):
            z = (vec[idx] - self._feat_mean[idx]) / self._feat_std[idx]
            if abs(z) >= 2.0:
                deviations.append((abs(z), f"{name}={vec[idx]:.2f} ({z:+.1f}σ)"))
        deviations.sort(key=lambda item: item[0], reverse=True)
        deviating_dimensions = [label for _, label in deviations[:4]]

        latency_us = (time.perf_counter_ns() - start_ns) / 1_000.0
        return TelemetryRiskResult(
            anomaly_score=anomaly_score,
            deviating_dimensions=deviating_dimensions,
            latency_us=latency_us,
        )

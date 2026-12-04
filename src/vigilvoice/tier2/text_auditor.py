"""Calibrated ML text risk auditor using word + char_wb TF-IDF and Platt scaling."""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import FeatureUnion

from vigilvoice.tier2.corpus import CorpusSample, generate_training_corpus


@dataclass(frozen=True)
class CalibrationMetrics:
    """Out-of-distribution group-disjoint calibration and classification metrics."""

    brier_score: float
    ece: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    train_size: int
    val_size: int


@dataclass(frozen=True)
class TextRiskResult:
    """Calibrated probability, top contributing n-grams, and inference latency."""

    probability: float
    top_features: list[str]
    latency_us: float


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) across uniform probability bins."""
    if len(y_true) == 0:
        return 0.0
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = float(len(y_true))
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        bin_acc = float(np.mean(y_true[mask]))
        bin_conf = float(np.mean(y_prob[mask]))
        ece += (count / n_total) * abs(bin_acc - bin_conf)
    return float(ece)


class CalibratedTextAuditor:
    """Platt-calibrated text risk classifier resilient to ASR garbling and Hinglish."""

    def __init__(self, seed: int = 42) -> None:
        self._seed = seed
        self._vectorizer = FeatureUnion(
            transformer_list=[
                (
                    "word",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        max_features=4000,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        sublinear_tf=True,
                        max_features=6000,
                    ),
                ),
            ]
        )
        base_lr = LogisticRegression(
            C=1.5,
            class_weight="balanced",
            max_iter=500,
            random_state=seed,
        )
        self._classifier = CalibratedClassifierCV(
            estimator=base_lr,
            method="sigmoid",
            cv=3,
        )
        self._avg_coef_list: list[float] = []
        self._feature_names_list: list[str] = []
        self._word_analyzer: Callable[[str], list[str]] | None = None
        self._char_analyzer: Callable[[str], list[str]] | None = None
        self._word_vocab: dict[str, int] = {}
        self._char_vocab: dict[str, int] = {}
        self._word_idf: list[float] = []
        self._char_idf: list[float] = []
        self._word_dim: int = 0
        self._platt_heads: tuple[tuple[list[float], float, float, float], ...] = ()
        self.calibration_metrics: CalibrationMetrics | None = None

    @classmethod
    def train_default(cls, seed: int = 42) -> CalibratedTextAuditor:
        """Build procedural corpus and fit a calibrated auditor on group-disjoint splits."""
        auditor = cls(seed=seed)
        corpus = generate_training_corpus(seed=seed)
        auditor.fit(corpus)
        return auditor

    def fit(self, corpus: list[CorpusSample]) -> CalibrationMetrics:
        """Fit on a GroupShuffleSplit train fold and evaluate strictly on unseen groups."""
        texts = [sample.text for sample in corpus]
        labels = np.array([sample.label for sample in corpus], dtype=np.int64)
        groups = np.array([sample.template_group_id for sample in corpus])

        splitter = GroupShuffleSplit(n_splits=12, test_size=0.25, random_state=self._seed)
        best_split: tuple[np.ndarray, np.ndarray] | None = None
        best_balance_diff = 1.0
        for cand_train, cand_val in splitter.split(texts, labels, groups):
            if len(np.unique(labels[cand_train])) < 2 or len(np.unique(labels[cand_val])) < 2:
                continue
            val_pos_rate = float(np.mean(labels[cand_val]))
            train_pos_rate = float(np.mean(labels[cand_train]))
            diff = abs(val_pos_rate - train_pos_rate)
            if diff < best_balance_diff:
                best_balance_diff = diff
                best_split = (cand_train, cand_val)

        if best_split is None:
            raise ValueError("Unable to obtain a group-disjoint split containing both classes.")

        train_idx, val_idx = best_split
        train_texts = [texts[i] for i in train_idx]
        val_texts = [texts[i] for i in val_idx]
        y_train = labels[train_idx]
        y_val = labels[val_idx]

        x_train = self._vectorizer.fit_transform(train_texts)
        x_val = self._vectorizer.transform(val_texts)

        self._classifier.fit(x_train, y_train)
        self._cache_fast_inference_state()

        val_probs = self._classifier.predict_proba(x_val)[:, 1]
        val_preds = (val_probs >= 0.5).astype(np.int64)

        metrics = CalibrationMetrics(
            brier_score=float(brier_score_loss(y_val, val_probs)),
            ece=compute_ece(y_val, val_probs, n_bins=10),
            precision=float(precision_score(y_val, val_preds, zero_division=0)),
            recall=float(recall_score(y_val, val_preds, zero_division=0)),
            f1=float(f1_score(y_val, val_preds, zero_division=0)),
            roc_auc=float(roc_auc_score(y_val, val_probs)),
            train_size=len(train_texts),
            val_size=len(val_texts),
        )
        self.calibration_metrics = metrics
        return metrics

    def _cache_fast_inference_state(self) -> None:
        word_vec: TfidfVectorizer = self._vectorizer.transformer_list[0][1]
        char_vec: TfidfVectorizer = self._vectorizer.transformer_list[1][1]
        self._word_analyzer = word_vec.build_analyzer()
        self._char_analyzer = char_vec.build_analyzer()
        self._word_vocab = dict(word_vec.vocabulary_)
        self._char_vocab = dict(char_vec.vocabulary_)
        self._word_idf = word_vec.idf_.tolist()
        self._char_idf = char_vec.idf_.tolist()
        self._word_dim = len(self._word_vocab)

        heads: list[tuple[list[float], float, float, float]] = []
        coefs: list[np.ndarray] = []
        for cc in self._classifier.calibrated_classifiers_:
            coef = np.asarray(cc.estimator.coef_[0], dtype=np.float64)
            intercept = float(cc.estimator.intercept_[0])
            cal = cc.calibrators[0]
            heads.append((coef.tolist(), intercept, float(cal.a_), float(cal.b_)))
            coefs.append(coef)
        self._platt_heads = tuple(heads)
        self._avg_coef_list = np.mean(np.vstack(coefs), axis=0).tolist()
        self._feature_names_list = [str(n) for n in self._vectorizer.get_feature_names_out()]

    def score(self, normalized_text: str) -> TextRiskResult:
        """Compute calibrated risk probability and top contributing n-grams in ~150 us."""
        if (
            self._word_analyzer is None
            or self._char_analyzer is None
            or not self._platt_heads
        ):
            raise RuntimeError("CalibratedTextAuditor must be fitted or loaded before scoring.")

        start_ns = time.perf_counter_ns()
        w_vocab = self._word_vocab
        c_vocab = self._char_vocab
        w_idf = self._word_idf
        c_idf = self._char_idf
        w_dim = self._word_dim

        w_tf = Counter(
            w_vocab[tok] for tok in self._word_analyzer(normalized_text) if tok in w_vocab
        )
        c_tf = Counter(
            c_vocab[tok] for tok in self._char_analyzer(normalized_text) if tok in c_vocab
        )

        active: list[tuple[int, float]] = []
        if w_tf:
            w_vals = [(idx, (1.0 + math.log(cnt)) * w_idf[idx]) for idx, cnt in w_tf.items()]
            w_norm = math.sqrt(sum(v * v for _, v in w_vals)) or 1.0
            active.extend((idx, v / w_norm) for idx, v in w_vals)
        if c_tf:
            c_vals = [(idx, (1.0 + math.log(cnt)) * c_idf[idx]) for idx, cnt in c_tf.items()]
            c_norm = math.sqrt(sum(v * v for _, v in c_vals)) or 1.0
            active.extend((w_dim + idx, v / c_norm) for idx, v in c_vals)

        prob_sum = 0.0
        for coef, intercept, a_val, b_val in self._platt_heads:
            z = intercept + sum(val * coef[idx] for idx, val in active)
            exp_arg = max(-60.0, min(60.0, a_val * z + b_val))
            prob_sum += 1.0 / (1.0 + math.exp(exp_arg))
        prob = float(max(0.0, min(1.0, prob_sum / len(self._platt_heads))))

        top_features: list[str] = []
        if active:
            avg_coef = self._avg_coef_list
            contribs = [(val * avg_coef[idx], idx) for idx, val in active]
            contribs.sort(key=lambda item: item[0], reverse=True)
            for c_val, idx in contribs[:5]:
                if c_val > 0.0:
                    top_features.append(self._feature_names_list[idx])

        latency_us = (time.perf_counter_ns() - start_ns) / 1_000.0
        return TextRiskResult(
            probability=prob,
            top_features=top_features,
            latency_us=latency_us,
        )

    def save(self, path: Path | str) -> None:
        """Persist trained vectorizer, calibrated classifier, and metrics via joblib."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target, compress=3)

    @classmethod
    def load(cls, path: Path | str) -> CalibratedTextAuditor:
        """Load a previously serialized CalibratedTextAuditor artifact."""
        loaded = joblib.load(Path(path))
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected CalibratedTextAuditor artifact, got {type(loaded).__name__}")
        if loaded._word_analyzer is None or not loaded._platt_heads:
            loaded._cache_fast_inference_state()
        return loaded

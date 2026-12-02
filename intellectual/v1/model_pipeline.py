"""
Единый пайплайн: обучение (CV + подбор порога) -> тест -> SHAP-анализ.

Запуск (настройки берутся из config.yaml):
    python pipeline.py train
    python pipeline.py evaluate
    python pipeline.py explain --indexes 0 1 2 4
    python pipeline.py all                # train + evaluate + explain
    python pipeline.py train --config experiments/exp2.yaml

Зависимости: pip install pyyaml scikit-learn shap joblib pandas matplotlib
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report,
    confusion_matrix, f1_score, fbeta_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

LABELS = ["Не подходит (0)", "Подходит (1)"]


# ==============================================================================
# Конфигурация
# ==============================================================================
@dataclass
class Config:
    data_path: str = ""                       # путь к CSV
    sep: str = ";"
    target_col: str = "usable_as_links_frame"
    feature_cols: list[str] = field(default_factory=lambda: [])  # список признаков
    model_path: str = "model.pkl"

    # кросс-валидация
    n_splits: int = 5
    n_repeats: int = 10
    random_state: int = 42

    # подбор порога
    threshold_beta: float = 0.5               # F0.5 -> упор на Precision
    threshold_min: float = 0.01
    threshold_max: float = 0.99
    threshold_step: float = 0.01

    rf_params: dict = field(default_factory=lambda: dict(
        n_estimators=100,
        max_depth=3,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ))

    # SHAP
    shap_max_display_beeswarm: int = 15
    shap_max_display_waterfall: int = 12
    shap_indexes: list[int] = field(default_factory=list)

    @property
    def threshold_grid(self) -> np.ndarray:
        return np.arange(self.threshold_min,
                         self.threshold_max + 1e-9, self.threshold_step)

    @classmethod
    def from_file(cls, path: str) -> "Config":
        """Загружает конфиг из YAML или JSON. Незаданные поля -- по умолчанию;
        rf_params дополняют значения по умолчанию, а не заменяют их."""
        with open(path, encoding="utf-8") as f:
            if path.lower().endswith(".json"):
                raw = json.load(f)
            else:
                raw = yaml.safe_load(f) or {}

        cfg = cls()
        rf_override = raw.pop("rf_params", {}) or {}
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Неизвестные ключи в конфиге: {sorted(unknown)}")
        for key, value in raw.items():
            setattr(cfg, key, value)
        cfg.rf_params.update(rf_override)
        return cfg


# ==============================================================================
# Обучение / тест
# ==============================================================================
class ModelPipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.model: RandomForestClassifier | None = None
        self.threshold: float = 0.5
        self.oof_probs: np.ndarray | None = None

    # ---------- данные ----------
    def load_data(self) -> tuple[pd.DataFrame, pd.Series]:
        df = pd.read_csv(self.cfg.data_path, sep=self.cfg.sep)
        return df[self.cfg.feature_cols], df[self.cfg.target_col]

    def _new_model(self) -> RandomForestClassifier:
        return RandomForestClassifier(**self.cfg.rf_params)

    # ---------- кросс-валидация ----------
    def cross_validate(self, X, y, verbose: bool = True) -> np.ndarray:
        """Repeated Stratified CV; возвращает усреднённые OOF-вероятности."""
        c = self.cfg
        rskf = RepeatedStratifiedKFold(
            n_splits=c.n_splits, n_repeats=c.n_repeats, random_state=c.random_state)

        probs_sum = np.zeros(len(X))
        counts = np.zeros(len(X))
        acc_scores, f1_scores = [], []

        for tr, va in rskf.split(X, y):
            model = self._new_model().fit(X.iloc[tr], y.iloc[tr])
            p = model.predict_proba(X.iloc[va])[:, 1]
            preds = (p >= 0.5).astype(int)

            probs_sum[va] += p
            counts[va] += 1
            acc_scores.append(accuracy_score(y.iloc[va], preds))
            f1_scores.append(f1_score(y.iloc[va], preds, zero_division=0))

        self.oof_probs = probs_sum / counts

        if verbose:
            print("=== RANDOM FOREST (CV, порог 0.5) ===")
            print(f"Accuracy: {np.mean(acc_scores):.4f} (+/- {np.std(acc_scores):.4f})")
            print(f"F1-Score: {np.mean(f1_scores):.4f}")
            print(f"ROC-AUC (OOF): {roc_auc_score(y, self.oof_probs):.4f}\n")
        return self.oof_probs

    # ---------- порог ----------
    def optimize_threshold(self, y, probs=None, verbose: bool = True) -> float:
        probs = self.oof_probs if probs is None else probs
        best = dict(f=-1.0, t=0.5, p=0.0, r=0.0)

        for t in self.cfg.threshold_grid:
            preds = (probs >= t).astype(int)
            f = fbeta_score(y, preds, beta=self.cfg.threshold_beta, zero_division=0)
            if f > best["f"]:
                best = dict(
                    f=f, t=t,
                    p=precision_score(y, preds, zero_division=0),
                    r=recall_score(y, preds, zero_division=0),
                )

        self.threshold = float(best["t"])
        if verbose:
            acc = accuracy_score(y, (probs >= self.threshold).astype(int))
            print(f"=== ОПТИМИЗАЦИЯ ПОРОГА ПО F{self.cfg.threshold_beta}-SCORE ===")
            print(f"Порог:     {self.threshold:.2f}")
            print(f"F-score:   {best['f']:.4f}")
            print(f"Precision: {best['p']:.4f}")
            print(f"Recall:    {best['r']:.4f}")
            print(f"Accuracy:  {acc:.4f}\n")
        return self.threshold

    # ---------- финальная модель ----------
    def fit_final(self, X, y) -> "ModelPipeline":
        self.model = self._new_model().fit(X, y)
        return self

    def save(self):
        joblib.dump({"model": self.model, "threshold": self.threshold},
                    self.cfg.model_path)
        print(f"Модель сохранена: {self.cfg.model_path}")

    def load(self) -> "ModelPipeline":
        payload = joblib.load(self.cfg.model_path)
        self.model = payload["model"]
        self.threshold = payload.get("threshold", 0.5)
        print(f"Модель загружена (порог: {self.threshold:.2f})\n")
        return self

    # ---------- полный цикл обучения ----------
    def train(self, plot: bool = True):
        X, y = self.load_data()

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=42)

        self.cross_validate(X_tr, y_tr)
        if plot:
            self.plot_confusion(y_tr, (self.oof_probs >= 0.5).astype(int),
                                title="Матрица ошибок (OOF, порог 0.5)")
        self.optimize_threshold(y_tr)
        if plot:
            self.plot_confusion(
                y_tr, (self.oof_probs >= self.threshold).astype(int),
                title=f"Матрица ошибок (OOF, порог {self.threshold:.2f})")
        self.fit_final(X_tr, y_tr)
        self.save()
        return self

    # ---------- тест ----------
    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def evaluate(self, X=None, y=None, plot: bool = True) -> dict:
        """Если X, y не переданы -- берутся все данные из CSV
        (оценка будет оптимистичной: модель их уже видела)."""
        if X is None or y is None:
            X, y = self.load_data()

        probs = self.predict_proba(X)
        preds = (probs >= self.threshold).astype(int)

        metrics = {
            "Accuracy": accuracy_score(y, preds),
            "Precision": precision_score(y, preds, zero_division=0),
            "Recall": recall_score(y, preds, zero_division=0),
            "F1-Score": f1_score(y, preds, zero_division=0),
            "F0.5-Score": fbeta_score(y, preds, beta=0.5, zero_division=0),
            "ROC-AUC": roc_auc_score(y, probs),
        }
        print("=== РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ МОДЕЛИ ===")
        for k, v in metrics.items():
            print(f"{k:<11}: {v:.4f}")
        print("\n=== ОТЧЁТ КЛАССИФИКАЦИИ ===")
        print(classification_report(y, preds, target_names=LABELS))

        if plot:
            self.plot_confusion(
                y, preds, title=f"Матрица ошибок (порог = {self.threshold:.2f})")
        return metrics

    # ---------- графики ----------
    @staticmethod
    def plot_confusion(y_true, y_pred, title: str = "Матрица ошибок"):
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(
            cmap=plt.cm.Blues, ax=ax, values_format="d")
        ax.set_title(title)
        ax.grid(False)
        plt.show()


# ==============================================================================
# SHAP
# ==============================================================================
class ShapAnalyzer:
    def __init__(self, pipeline: ModelPipeline):
        self.pipe = pipeline
        self.explanation = None

    def compute(self, X) -> "ShapAnalyzer":
        explainer = shap.TreeExplainer(self.pipe.model)
        exp = explainer(X)
        # бинарная классификация: берём срез по положительному классу
        self.explanation = exp[:, :, 1] if exp.values.ndim == 3 else exp
        return self

    def beeswarm(self, max_display: int | None = None):
        max_display = max_display or self.pipe.cfg.shap_max_display_beeswarm
        shap.plots.beeswarm(self.explanation, max_display=max_display,
                            plot_size=(10, 6), show=False)
        plt.tight_layout()
        plt.show()

    def waterfall(self, indexes, max_display: int | None = None):
        max_display = max_display or self.pipe.cfg.shap_max_display_waterfall
        for i in sorted(indexes):
            shap.plots.waterfall(self.explanation[i], max_display=max_display,
                                 show=False)
            fig = plt.gcf()
            fig.set_size_inches(10, 6)
            fig.subplots_adjust(left=0.35)  # место под длинные названия
            plt.title(f"Объект {i}")
            plt.show()

    def run(self, X, indexes=()):
        self.compute(X)
        self.beeswarm()
        if len(indexes):
            self.waterfall(indexes)


# ==============================================================================
# Точка входа
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("mode", choices=["train", "evaluate", "explain", "all"])
    parser.add_argument("--config", default="config.yaml",
                        help="путь к YAML/JSON-конфигу (по умолчанию config.yaml)")
    parser.add_argument("--data", help="путь к CSV (перекрывает data_path из конфига)")
    parser.add_argument("--indexes", type=int, nargs="*",
                        help="индексы объектов для SHAP waterfall "
                             "(перекрывают shap_indexes из конфига)")
    args = parser.parse_args()

    cfg = Config.from_file(args.config)
    if args.data:
        cfg.data_path = args.data
    if args.indexes is not None:
        cfg.shap_indexes = args.indexes

    pipe = ModelPipeline(cfg)

    if args.mode in ("train", "all"):
        pipe.train()
    if args.mode in ("evaluate", "explain", "all") and pipe.model is None:
        pipe.load()
    if args.mode in ("evaluate", "all"):
        X, y = pipe.load_data()

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=42)
        pipe.evaluate(X_te, y_te)

    if args.mode in ("explain", "all"):
        X, _ = pipe.load_data()
        ShapAnalyzer(pipe).run(X, cfg.shap_indexes)


if __name__ == "__main__":
    main()
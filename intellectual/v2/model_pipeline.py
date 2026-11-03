"""
Единый пайплайн: обучение (CV + подбор порога) -> тест -> nested CV -> SHAP.

Принцип: порог НИКОГДА не подбирается на данных, по которым считаются
итоговые метрики.

Режимы (настройки берутся из config.yaml):
    python pipeline.py train        # split train/test -> CV + порог на train -> модель
    python pipeline.py evaluate     # метрики на отложенной тестовой выборке
    python pipeline.py nested-cv    # несмещённая оценка через nested CV
    python pipeline.py explain --indexes 0 1 2 4
    python pipeline.py all          # train + evaluate + nested-cv + explain
    python pipeline.py train --config experiments/exp2.yaml

Откуда берётся тест:
    * test_path задан в конфиге -> data_path целиком идёт в train, test_path -- в тест;
    * иначе стратифицированный split data_path (test_size, random_state).

Зависимости: pip install pyyaml scikit-learn shap joblib pandas matplotlib
"""
from __future__ import annotations

import argparse
import json
import platform
from dataclasses import dataclass, field

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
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
    test_path: str = ""                       # необязательный отдельный CSV для теста
    sep: str = ";"
    target_col: str = "usable_as_links_frame"
    feature_cols: list[str] = field(default_factory=lambda: [])  # список признаков
    model_path: str = "model.pkl"

    # отложенная тестовая выборка (если test_path не задан)
    test_size: float = 0.2

    # кросс-валидация (на train; во внешнем цикле nested CV)
    n_splits: int = 5
    n_repeats: int = 10
    random_state: int = 42

    # внутренний цикл nested CV (подбор порога внутри каждого внешнего train-фолда)
    inner_n_splits: int = 5
    inner_n_repeats: int = 3
    nested_results_path: str = "nested_cv_results.csv"

    # подбор порога
    threshold_beta: float = 0.5               # F0.5 -> упор на Precision
    threshold_min: float = 0.01
    threshold_max: float = 0.99
    threshold_step: float = 0.01

    # бутстрэп-доверительные интервалы на тесте
    n_bootstrap: int = 1000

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
    def load_data(self, path: str | None = None) -> tuple[pd.DataFrame, pd.Series]:
        df = pd.read_csv(path or self.cfg.data_path, sep=self.cfg.sep)
        return df[self.cfg.feature_cols], df[self.cfg.target_col]

    def split_holdout(self):
        """Возвращает X_train, X_test, y_train, y_test. Детерминированно
        (random_state из конфига), поэтому evaluate получает тот же тест, что и train."""
        c = self.cfg
        if c.test_path:
            X_tr, y_tr = self.load_data(c.data_path)
            X_te, y_te = self.load_data(c.test_path)
        else:
            X, y = self.load_data()
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=c.test_size, stratify=y,
                random_state=c.random_state)
        return X_tr, X_te, y_tr, y_te

    def _new_model(self) -> RandomForestClassifier:
        return RandomForestClassifier(**self.cfg.rf_params)

    # ---------- кросс-валидация ----------
    def _oof_probs(self, X, y, n_splits, n_repeats, seed):
        """Repeated Stratified CV; возвращает усреднённые OOF-вероятности
        и списки accuracy/F1 по фолдам (при пороге 0.5)."""
        rskf = RepeatedStratifiedKFold(
            n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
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
        return probs_sum / counts, acc_scores, f1_scores

    def cross_validate(self, X, y, verbose: bool = True) -> np.ndarray:
        c = self.cfg
        self.oof_probs, acc_scores, f1_scores = self._oof_probs(
            X, y, c.n_splits, c.n_repeats, c.random_state)
        if verbose:
            print("=== RANDOM FOREST (CV на train, порог 0.5) ===")
            print(f"Accuracy: {np.mean(acc_scores):.4f} (+/- {np.std(acc_scores):.4f})")
            print(f"F1-Score: {np.mean(f1_scores):.4f}")
            print(f"ROC-AUC (OOF): {roc_auc_score(y, self.oof_probs):.4f}\n")
        return self.oof_probs

    # ---------- порог ----------
    def _best_threshold(self, y, probs) -> dict:
        best = dict(f=-1.0, t=0.5, p=0.0, r=0.0)
        for t in self.cfg.threshold_grid:
            preds = (probs >= t).astype(int)
            f = fbeta_score(y, preds, beta=self.cfg.threshold_beta, zero_division=0)
            if f > best["f"]:
                best = dict(
                    f=f, t=float(t),
                    p=precision_score(y, preds, zero_division=0),
                    r=recall_score(y, preds, zero_division=0),
                )
        return best

    def optimize_threshold(self, y, probs=None, verbose: bool = True) -> float:
        probs = self.oof_probs if probs is None else probs
        best = self._best_threshold(y, probs)
        self.threshold = best["t"]
        if verbose:
            acc = accuracy_score(y, (probs >= self.threshold).astype(int))
            print(f"=== ОПТИМИЗАЦИЯ ПОРОГА ПО F{self.cfg.threshold_beta}-SCORE (только train, OOF) ===")
            print(f"Порог:     {self.threshold:.2f}")
            print(f"F-score:   {best['f']:.4f}  <- оптимистичная оценка (порог подобран здесь же)")
            print(f"Precision: {best['p']:.4f}")
            print(f"Recall:    {best['r']:.4f}")
            print(f"Accuracy:  {acc:.4f}\n")
        return self.threshold

    # ---------- финальная модель ----------
    def fit_final(self, X, y) -> "ModelPipeline":
        self.model = self._new_model().fit(X, y)
        return self

    def save(self):
        joblib.dump({
            "model": self.model,
            "threshold": self.threshold,
            "feature_cols": self.cfg.feature_cols,
            "rf_params": self.cfg.rf_params,
            "random_state": self.cfg.random_state,
            "versions": {
                "python": platform.python_version(),
                "sklearn": sklearn.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
        }, self.cfg.model_path)
        print(f"Модель сохранена: {self.cfg.model_path}")

    def load(self) -> "ModelPipeline":
        payload = joblib.load(self.cfg.model_path)
        self.model = payload["model"]
        self.threshold = payload.get("threshold", 0.5)
        saved_cols = payload.get("feature_cols")
        if saved_cols and list(saved_cols) != list(self.cfg.feature_cols):
            raise ValueError("feature_cols в конфиге не совпадают с теми, "
                             "на которых обучена модель.")
        print(f"Модель загружена (порог: {self.threshold:.2f})\n")
        return self

    # ---------- полный цикл обучения (только train-часть) ----------
    def train(self, plot: bool = True):
        X_tr, X_te, y_tr, _ = self.split_holdout()
        print(f"Train: {len(X_tr)} объектов, test (не используется при обучении): "
              f"{len(X_te)} объектов\n")

        self.cross_validate(X_tr, y_tr)
        if plot:
            self.plot_confusion(y_tr, (self.oof_probs >= 0.5).astype(int),
                                title="Матрица ошибок (train OOF, порог 0.5)")
        self.optimize_threshold(y_tr)
        if plot:
            self.plot_confusion(
                y_tr, (self.oof_probs >= self.threshold).astype(int),
                title=f"Матрица ошибок (train OOF, порог {self.threshold:.2f})")
        self.fit_final(X_tr, y_tr)
        self.save()
        return self

    # ---------- тест ----------
    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def _bootstrap_ci(self, y, probs, rng_seed: int | None = None) -> dict:
        """95% бутстрэп-интервалы Precision/Recall/F0.5 на тестовой выборке."""
        n_boot = self.cfg.n_bootstrap
        if n_boot <= 0:
            return {}
        rng = np.random.default_rng(self.cfg.random_state if rng_seed is None else rng_seed)
        y_arr = np.asarray(y)
        preds = (probs >= self.threshold).astype(int)
        stats = {"Precision": [], "Recall": [], "F0.5-Score": []}
        for _ in range(n_boot):
            idx = rng.integers(0, len(y_arr), len(y_arr))
            yt, yp = y_arr[idx], preds[idx]
            stats["Precision"].append(precision_score(yt, yp, zero_division=0))
            stats["Recall"].append(recall_score(yt, yp, zero_division=0))
            stats["F0.5-Score"].append(fbeta_score(yt, yp, beta=0.5, zero_division=0))
        return {k: tuple(np.percentile(v, [2.5, 97.5])) for k, v in stats.items()}

    def evaluate(self, X=None, y=None, plot: bool = True, on_train: bool = False) -> dict:
        """По умолчанию -- отложенная тестовая выборка (порог и модель её не видели).
        on_train=True оценивает на train: цифры оптимистичны и не годятся для статьи."""
        if X is None or y is None:
            X_tr, X_te, y_tr, y_te = self.split_holdout()
            X, y = (X_tr, y_tr) if on_train else (X_te, y_te)
            if on_train:
                print("!!! ВНИМАНИЕ: оценка на обучающих данных, метрики оптимистичны !!!\n")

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
        cis = self._bootstrap_ci(y, probs)

        print(f"=== РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ (n={len(y)}, порог {self.threshold:.2f}) ===")
        for k, v in metrics.items():
            ci = f"  95% CI [{cis[k][0]:.3f}; {cis[k][1]:.3f}]" if k in cis else ""
            print(f"{k:<11}: {v:.4f}{ci}")
        print("\n=== ОТЧЁТ КЛАССИФИКАЦИИ ===")
        print(classification_report(y, preds, target_names=LABELS))

        if plot:
            self.plot_confusion(
                y, preds, title=f"Матрица ошибок (тест, порог = {self.threshold:.2f})")
        return metrics

    # ---------- nested CV ----------
    def nested_cv(self, X=None, y=None) -> pd.DataFrame:
        """Несмещённая оценка всей процедуры (обучение + подбор порога).

        Внешний цикл: RepeatedStratifiedKFold(n_splits, n_repeats).
        В каждом внешнем train-фолде порог подбирается внутренним CV
        (inner_n_splits x inner_n_repeats), внешний test-фолд в подборе не участвует.
        """
        c = self.cfg
        if X is None or y is None:
            X, y = self.load_data()

        outer = RepeatedStratifiedKFold(
            n_splits=c.n_splits, n_repeats=c.n_repeats, random_state=c.random_state)
        total = c.n_splits * c.n_repeats
        rows = []

        for k, (tr, te) in enumerate(outer.split(X, y)):
            X_tr, y_tr = X.iloc[tr], y.iloc[tr]
            X_te, y_te = X.iloc[te], y.iloc[te]

            oof, _, _ = self._oof_probs(
                X_tr, y_tr, c.inner_n_splits, c.inner_n_repeats, c.random_state + k)
            best = self._best_threshold(y_tr, oof)
            t = best["t"]

            model = self._new_model().fit(X_tr, y_tr)
            p = model.predict_proba(X_te)[:, 1]
            pr = (p >= t).astype(int)
            pr05 = (p >= 0.5).astype(int)

            rows.append({
                "fold": k,
                "threshold": t,
                "Accuracy": accuracy_score(y_te, pr),
                "Precision": precision_score(y_te, pr, zero_division=0),
                "Recall": recall_score(y_te, pr, zero_division=0),
                "F0.5-Score": fbeta_score(y_te, pr, beta=0.5, zero_division=0),
                "ROC-AUC": roc_auc_score(y_te, p),
                "Precision@0.5": precision_score(y_te, pr05, zero_division=0),
                "F0.5@0.5": fbeta_score(y_te, pr05, beta=0.5, zero_division=0),
            })
            if (k + 1) % 10 == 0 or k + 1 == total:
                print(f"  nested CV: {k + 1}/{total} внешних фолдов")

        res = pd.DataFrame(rows)
        res.to_csv(c.nested_results_path, index=False)

        # «кажущаяся» оценка: порог подобран и проверен на одних и тех же OOF
        oof_all, _, _ = self._oof_probs(X, y, c.n_splits, c.n_repeats, c.random_state)
        apparent = self._best_threshold(y, oof_all)

        print("\n=== NESTED CV (несмещённая оценка; среднее +/- std по внешним фолдам) ===")
        for col in ["Accuracy", "Precision", "Recall", "F0.5-Score", "ROC-AUC",
                    "Precision@0.5", "F0.5@0.5"]:
            print(f"{col:<14}: {res[col].mean():.4f} (+/- {res[col].std():.4f})")
        print(f"{'Порог':<14}: {res['threshold'].mean():.3f} "
              f"(+/- {res['threshold'].std():.3f}), "
              f"min {res['threshold'].min():.2f}, max {res['threshold'].max():.2f}")

        optimism = apparent["f"] - res["F0.5-Score"].mean()
        print("\n=== ОЦЕНКА ОПТИМИЗМА ===")
        print(f"F0.5 при пороге, подобранном на всей выборке: {apparent['f']:.4f} "
              f"(порог {apparent['t']:.2f})")
        print(f"F0.5 в nested CV:                              {res['F0.5-Score'].mean():.4f}")
        print(f"Оптимизм (разница):                            {optimism:+.4f}")
        print(f"\nРезультаты по фолдам сохранены: {c.nested_results_path}\n")
        return res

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
    parser.add_argument("mode", choices=["train", "evaluate", "nested-cv", "explain", "all"])
    parser.add_argument("--config", default="config.yaml",
                        help="путь к YAML/JSON-конфигу (по умолчанию config.yaml)")
    parser.add_argument("--data", help="путь к CSV (перекрывает data_path из конфига)")
    parser.add_argument("--indexes", type=int, nargs="*",
                        help="индексы объектов для SHAP waterfall "
                             "(перекрывают shap_indexes из конфига)")
    parser.add_argument("--on-train", action="store_true",
                        help="evaluate на train вместо теста (оптимистично, только для диагностики)")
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
        pipe.evaluate(on_train=args.on_train)
    if args.mode in ("nested-cv", "all"):
        pipe.nested_cv()
    if args.mode in ("explain", "all"):
        X, _ = pipe.load_data()
        ShapAnalyzer(pipe).run(X, cfg.shap_indexes)


if __name__ == "__main__":
    main()
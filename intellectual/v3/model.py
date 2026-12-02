"""Пайплайн обучения RF для классификации «подходит / не подходит» без групп.

Честная оценка: вложенная CV (nested). Порог решения подбирается ТОЛЬКО внутри
train-части каждого внешнего фолда, а метрики считаются на внешнем test-фолде.
Итоговая модель и итоговый порог получаются на всех данных.
"""
from dataclasses import dataclass, field
from typing import List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold


@dataclass
class Config:
    data_path: str = "../../static/links_materials_with_brand_names.csv"
    sep: str = ";"
    target_col: str = "usable_as_links_terminal_flanges"
    feature_cols: List[str] = field(default_factory=list)  # пусто -> все колонки, кроме target и drop_cols
    drop_cols: List[str] = field(default_factory=lambda: ["brand"])
    n_splits: int = 5          # внутренняя CV
    n_repeats: int = 5
    n_outer: int = 5           # внешняя CV (вложенная оценка)
    n_outer_repeats: int = 3   # повторы внешней CV с разным разбиением
    min_precision: float = 0.85  # порог: макс. recall при precision >= этого значения
    random_state: int = 42
    model_path: str = "v3_model.joblib"


class RFTrainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.model = None
        self.threshold = 0.5
        self.oof_probs = None
        self.nested_metrics = None

    # ---------- данные и модель ----------
    def load_data(self):
        c = self.cfg
        df = pd.read_csv(c.data_path, sep=c.sep)
        y = df[c.target_col].astype(int)
        cols = c.feature_cols or [x for x in df.columns if x not in [c.target_col, *c.drop_cols]]
        return df[cols].reset_index(drop=True), y.reset_index(drop=True)

    def _new_model(self):
        return RandomForestClassifier(
            n_estimators=500, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=-1,
            random_state=self.cfg.random_state)

    # ---------- чистые функции (ничего не пишут в self) ----------
    def _cv_probs(self, X, y):
        """Повторная стратифицированная CV -> усреднённые OOF-вероятности."""
        c = self.cfg
        rskf = RepeatedStratifiedKFold(n_splits=c.n_splits, n_repeats=c.n_repeats,
                                       random_state=c.random_state)
        s, n = np.zeros(len(X)), np.zeros(len(X))
        for tr, va in rskf.split(X, y):
            m = self._new_model().fit(X.iloc[tr], y.iloc[tr])
            s[va] += m.predict_proba(X.iloc[va])[:, 1]
            n[va] += 1
        return s / n

    def _find_threshold(self, y, probs):
        """Порог с максимальным recall при precision >= min_precision."""
        p, r, t = precision_recall_curve(y, probs)
        ok = p[:-1] >= self.cfg.min_precision
        if not ok.any():
            return 0.5
        # при равном recall берём наибольший порог (больше precision)
        idx = np.where(ok)[0]
        best = idx[r[:-1][idx] == r[:-1][idx].max()][-1]
        return float(t[best])

    # ---------- честная оценка ----------
    def nested_evaluate(self, X, y, verbose=True):
        c = self.cfg
        rows, thresholds = [], []
        for rep in range(c.n_outer_repeats):
            outer = StratifiedKFold(c.n_outer, shuffle=True, random_state=c.random_state + rep)
            pred = np.zeros(len(X), dtype=int)
            prob = np.zeros(len(X))
            for tr, te in outer.split(X, y):
                Xtr, ytr = X.iloc[tr], y.iloc[tr]
                thr = self._find_threshold(ytr, self._cv_probs(Xtr, ytr))  # только train-часть
                thresholds.append(thr)
                m = self._new_model().fit(Xtr, ytr)
                prob[te] = m.predict_proba(X.iloc[te])[:, 1]
                pred[te] = (prob[te] >= thr).astype(int)
            rows.append({
                "recall": recall_score(y, pred),
                "precision": precision_score(y, pred, zero_division=0),
                "f1": f1_score(y, pred, zero_division=0),
                "roc_auc": roc_auc_score(y, prob),
                "pr_auc": average_precision_score(y, prob),
            })
        m = pd.DataFrame(rows)
        self.nested_metrics = {"mean": m.mean(), "std": m.std(ddof=0),
                               "threshold_mean": float(np.mean(thresholds)),
                               "threshold_std": float(np.std(thresholds))}
        if verbose:
            print("=== NESTED CV (порог подбирается внутри train-фолдов) ===")
            for k in m:
                print(f"{k:10s}: {m[k].mean():.4f} (+/- {m[k].std(ddof=0):.4f})")
            print(f"threshold : {np.mean(thresholds):.3f} (+/- {np.std(thresholds):.3f})")
        return self.nested_metrics

    # ---------- итоговая модель ----------
    def cross_validate(self, X, y):
        self.oof_probs = self._cv_probs(X, y)
        return self.oof_probs

    def optimize_threshold(self, y):
        self.threshold = self._find_threshold(y, self.oof_probs)
        return self.threshold

    def fit_final(self, X, y):
        self.model = self._new_model().fit(X, y)
        return self.model

    def save(self):
        joblib.dump({"model": self.model, "threshold": self.threshold,
                     "features": list(self.model.feature_names_in_)}, self.cfg.model_path)

    def predict(self, X):
        return (self.model.predict_proba(X[list(self.model.feature_names_in_)])[:, 1]
                >= self.threshold).astype(int)

    def plot_confusion(self, y_true, y_pred, title=""):
        import matplotlib.pyplot as plt
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], ["Не подходит", "Подходит"])
        ax.set_yticks([0, 1], ["Не подходит", "Подходит"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center")
        ax.set_xlabel("Предсказано")
        ax.set_ylabel("Факт")
        ax.set_title(title, fontsize=10)
        fig.tight_layout()
        plt.show()

    # ---------- полный цикл ----------
    def train(self, plot: bool = True):
        X, y = self.load_data()
        self.nested_evaluate(X, y)           # честные метрики для отчёта
        self.cross_validate(X, y)            # OOF по всем данным
        self.optimize_threshold(y)           # итоговый порог боевой модели
        if plot:
            self.plot_confusion(y, (self.oof_probs >= self.threshold).astype(int),
                                title=f"OOF, порог {self.threshold:.2f} (иллюстрация, не оценка)")
        self.fit_final(X, y)
        self.save()
        return self


if __name__ == "__main__":
    import sys
    cfg = Config(data_path=sys.argv[1]) if len(sys.argv) > 1 else Config()
    RFTrainer(cfg).train(plot=False)
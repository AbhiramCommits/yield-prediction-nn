"""Pass/fail prediction on the real UCI SECOM semiconductor data.

    python src/secom.py

Downloads SECOM on the first run (2 MB, not committed): 1,567 production units,
590 sensor readings, 104 failures. Imputation, scaling and feature selection are
fitted on the training part of each split only.
"""

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

URL = "https://archive.ics.uci.edu/static/public/179/secom.zip"
DATA = Path("data/secom")
SEED = 42


def load():
    if not (DATA / "secom.data").exists():
        DATA.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=120) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        for name in ("secom.data", "secom_labels.data"):
            (DATA / name).write_bytes(archive.read(name))
    x = pd.read_csv(DATA / "secom.data", sep=r"\s+", header=None).to_numpy(float)
    labels = pd.read_csv(DATA / "secom_labels.data", sep=r"\s+", header=None)
    when = pd.to_datetime(labels[1], format="%d/%m/%Y %H:%M:%S")
    order = np.argsort(when.to_numpy(), kind="stable")
    return x[order], (labels[0].to_numpy() == 1).astype(int)[order]


class YieldNetClassifier(ClassifierMixin, BaseEstimator):
    """The 128-64-32 network from this repo with one pass/fail output."""

    def __init__(self, epochs=30, dropout=0.3, lr=1e-3, weight_decay=1e-3):
        self.epochs, self.dropout, self.lr, self.weight_decay = epochs, dropout, lr, weight_decay

    def fit(self, x, y):
        torch.manual_seed(SEED)
        self.classes_ = np.array([0, 1])
        layers, width = [], x.shape[1]
        for size in (128, 64, 32):
            layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(self.dropout)]
            width = size
        self.net_ = nn.Sequential(*layers, nn.Linear(width, 1))
        x, y = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
        loss = nn.BCEWithLogitsLoss(pos_weight=(y == 0).sum() / (y == 1).sum())
        optimizer = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        self.net_.train()
        for _ in range(self.epochs):
            for batch in torch.randperm(len(x)).split(64):
                optimizer.zero_grad()
                loss(self.net_(x[batch]).squeeze(1), y[batch]).backward()
                optimizer.step()
        return self

    @torch.no_grad()
    def predict_proba(self, x):
        self.net_.eval()
        p = torch.sigmoid(self.net_(torch.tensor(x, dtype=torch.float32)).squeeze(1)).numpy()
        return np.column_stack([1 - p, p])


def pipeline(model):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        VarianceThreshold(),
        StandardScaler(),
        SelectKBest(f_classif, k=40),
        model,
    )


def models():
    return {
        "Logistic regression": pipeline(LogisticRegression(C=0.01, class_weight="balanced", max_iter=2000)),
        "Random forest": pipeline(
            RandomForestClassifier(
                300, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=4, random_state=SEED
            )
        ),
        "Neural network": pipeline(YieldNetClassifier()),
    }


def scores(truth, p):
    flagged = np.argsort(-p)[: max(1, round(0.1 * len(p)))]
    return {
        "roc_auc": roc_auc_score(truth, p),
        "average_precision": average_precision_score(truth, p),
        "failures_found_in_top_10pct": truth[flagged].sum() / truth.sum(),
    }


def main():
    torch.set_num_threads(4)
    x, y = load()
    print(f"{len(y)} units, {x.shape[1]} sensors, {y.sum()} failures, {np.isnan(x).mean():.1%} of values missing")
    random_splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED).split(x, y))
    cut = int(0.7 * len(y))
    time_split = [(np.arange(cut), np.arange(cut, len(y)))]
    rows = []
    for split, folds in (("random, 5x5 folds", random_splits), ("train on first 70%, test on last 30%", time_split)):
        for name, model in models().items():
            runs = pd.DataFrame(
                [scores(y[test], model.fit(x[train], y[train]).predict_proba(x[test])[:, 1]) for train, test in folds]
            )
            row = {"split": split, "model": name, **runs.mean().to_dict()}
            row["roc_auc_sd"] = runs["roc_auc"].std() if len(runs) > 1 else np.nan
            rows.append(row)
    table = pd.DataFrame(rows).round(3)
    table.to_csv("results/secom.csv", index=False)
    print(table.to_string(index=False))
    print(f"failure rate: all {y.mean():.3f}, last 30% {y[cut:].mean():.3f} ({y[cut:].sum()} failures)")


if __name__ == "__main__":
    main()

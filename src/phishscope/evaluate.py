"""Splits, metrics, leakage audit and the full evaluation run."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .features import FEATURE_NAMES, MODES, featurize, registered_domain, split
from .model import PhishModel

FPR_TARGET = 0.01
LEAK_FLAG = 0.95
MAIN = "HGB + sigmoid"


def metrics(y, p, fpr_target: float = FPR_TARGET) -> dict:
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.flatnonzero(fpr <= fpr_target)
    i = ok[np.argmax(tpr[ok])]
    pos, neg = y.sum(), len(y) - y.sum()
    tp, fp = tpr[i] * pos, fpr[i] * neg
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "precision_at_1fpr": float(tp / (tp + fp)) if tp + fp else float("nan"),
        "recall_at_1fpr": float(tpr[i]),
        "fpr_at_threshold": float(fpr[i]),
        "brier": float(brier_score_loss(y, p)),
        "n": int(len(y)),
        "pos_rate": float(y.mean()),
    }


def reliability(y, p, bins: int = 10) -> list[dict]:
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        if m.any():
            out.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "mean_pred": float(p[m].mean()),
                        "frac_pos": float(y[m].mean()), "count": int(m.sum())})
    return out


def domains(urls) -> np.ndarray:
    return np.array([registered_domain(split(u)[1]) for u in urls], dtype=object)


def make_split(urls, y, kind: str, seed: int = 0, test_size: float = 0.2):
    """Return index arrays (fit, cal, test). "grouped" keeps each registered domain on one side."""
    idx = np.arange(len(y))
    if kind == "random":
        trn, test = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
        fit, cal = train_test_split(trn, test_size=0.2, stratify=y[trn], random_state=seed + 1)
        return fit, cal, test
    groups = domains(urls)
    trn, test = next(GroupShuffleSplit(1, test_size=test_size, random_state=seed).split(idx, y, groups))
    f, c = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed + 1).split(trn, y[trn], groups[trn]))
    return trn[f], trn[c], test


def single_feature_auc(x, y) -> float:
    """Ranking power of one feature alone, direction-free (0.5 = useless, 1.0 = perfect)."""
    x = np.asarray(x, dtype=float)
    if np.nanstd(x) == 0:
        return 0.5
    a = roc_auc_score(y, np.nan_to_num(x))
    return float(max(a, 1 - a))


def leakage_audit(df: pd.DataFrame, X_raw: np.ndarray, fit, test, extra_cols=()) -> list[dict]:
    """Score every feature alone. Monotone AUC on all rows plus a 1-feature boosted model on the test split."""
    y = df["y"].to_numpy()
    rows = []
    for j, name in enumerate(FEATURE_NAMES):
        col = X_raw[:, j]
        tree = HistGradientBoostingClassifier(max_iter=30, random_state=0).fit(col[fit, None], y[fit])
        p = tree.predict_proba(col[test, None])[:, 1]
        rows.append({"feature": name, "source": "phishscope", "auc": single_feature_auc(col, y),
                     "tree_auc": single_feature_auc(p, y[test]),
                     "rate_phish": float(col[y == 1].mean()), "rate_legit": float(col[y == 0].mean())})
    shape = pd.Series(df["url"]).str.match(r"^https://www\.[^/?#]+/?$").to_numpy(dtype=float)
    rows.append({"feature": "https + www + no path (combined)", "source": "URL shape check", "auc": single_feature_auc(shape, y),
                 "tree_auc": None, "rate_phish": float(shape[y == 1].mean()), "rate_legit": float(shape[y == 0].mean())})
    for c in extra_cols:
        col = df[c].to_numpy(dtype=float)
        rows.append({"feature": c, "source": "PhiUSIIL column (not used)", "auc": single_feature_auc(col, y),
                     "tree_auc": None, "rate_phish": float(np.nanmean(col[y == 1])),
                     "rate_legit": float(np.nanmean(col[y == 0]))})
    for r in rows:
        r["flag"] = max(r["auc"], r["tree_auc"] or 0) >= LEAK_FLAG
    rows.sort(key=lambda r: -max(r["auc"], r["tree_auc"] or 0))
    return rows


def format_artifacts(urls, y) -> list[dict]:
    """Share of each class matching the https://www.<domain> shape that PhiUSIIL uses for legit URLs."""
    s = pd.Series(urls)
    checks = {
        "starts with https://": s.str.startswith("https://"),
        "host starts with www.": s.str.contains(r"^[a-zA-Z]+://www\.", regex=True),
        "no path after the host": s.str.match(r"^[a-zA-Z]+://[^/?#]+/?$"),
        "all three at once": s.str.match(r"^https://www\.[^/?#]+/?$"),
    }
    y = np.asarray(y)
    return [{"check": k, "phish": float(v[y == 1].mean()), "legit": float(v[y == 0].mean())}
            for k, v in checks.items()]


def run(df: pd.DataFrame, seed: int = 0, audit_cols=(), log=print) -> dict:
    urls, y = df["url"].tolist(), df["y"].to_numpy()
    t0 = time.time()
    X_raw = featurize(urls, "raw")
    log(f"featurized {len(urls)} URLs in {time.time() - t0:.1f}s")
    splits = {k: make_split(urls, y, k, seed) for k in ("random", "grouped")}
    results, curves = [], {}
    for mode in MODES:
        Xm = X_raw if mode == "raw" else featurize(urls, mode)  # one extra matrix at a time keeps memory flat
        for kind, (fit, cal, test) in splits.items():
            m = PhishModel(mode=mode).fit(Xm[fit], y[fit], Xm[cal], y[cal], seed)
            Xt = Xm[test]
            p, pi, raw, pb = m.proba(Xt), m.proba(Xt, "isotonic"), m.raw_proba(Xt), m.baseline_proba(Xt)
            for name, pp in ((MAIN, p), ("HGB + isotonic", pi), ("HGB uncalibrated", raw), ("logistic baseline", pb)):
                results.append({"mode": mode, "split": kind, "model": name, **metrics(y[test], pp)})
            curves[f"{mode}/{kind}"] = {"hgb": reliability(y[test], p), "iso": reliability(y[test], pi),
                                        "raw": reliability(y[test], raw), "logreg": reliability(y[test], pb)}
            r = results[-4]
            log(f"{mode:9s} {kind:7s} PR-AUC {r['pr_auc']:.4f}  ROC-AUC {r['roc_auc']:.4f}  "
                f"P@1%FPR {r['precision_at_1fpr']:.4f}  R@1%FPR {r['recall_at_1fpr']:.4f}  Brier {r['brier']:.4f}")
    fit, _, test = splits["grouped"]
    dom = domains(urls)
    overlap = len(set(dom[fit]) & set(dom[test]))
    rnd_fit, _, rnd_test = splits["random"]
    rnd_overlap_rows = float(np.isin(dom[rnd_test], list(set(dom[rnd_fit]))).mean())
    return {
        "n_rows": len(urls), "pos_rate": float(y.mean()), "seed": seed,
        "results": results, "reliability": curves,
        "leakage": leakage_audit(df, X_raw, fit, test, audit_cols),
        "artifacts": format_artifacts(urls, y),
        "grouped_domain_overlap": overlap,
        "random_test_rows_with_seen_domain": rnd_overlap_rows,
        "n_domains": int(len(set(dom))),
    }


def pick(results, mode, split_, model=MAIN) -> dict:
    return next(r for r in results if r["mode"] == mode and r["split"] == split_ and r["model"] == model)

import json

import numpy as np

from phishscope.evaluate import make_split, metrics, reliability, run
from phishscope.features import featurize
from phishscope.model import PhishModel


def _fit(syn, mode="host"):
    urls, y = syn["url"].tolist(), syn["y"].to_numpy()
    X = featurize(urls, mode)
    fit, cal, test = make_split(urls, y, "grouped", seed=0)
    return PhishModel(mode=mode).fit(X[fit], y[fit], X[cal], y[cal]), X[test], y[test]


def test_synthetic_model_learns(syn):
    m, X, y = _fit(syn)
    assert metrics(y, m.proba(X))["roc_auc"] > 0.85


def test_calibration_sanity(syn):
    m, X, y = _fit(syn)
    raw = m.raw_proba(X)
    order = np.argsort(raw)
    for method in ("sigmoid", "isotonic"):
        q = m.proba(X, method)
        assert ((q >= 0) & (q <= 1)).all()
        assert (np.diff(q[order]) >= -1e-9).all()  # both maps keep the ranking
    p = m.proba(X)
    assert abs(p.mean() - y.mean()) < 0.1  # calibrated mean tracks the base rate
    assert metrics(y, p)["brier"] < 0.25  # better than a coin flip


def test_metrics_known_values():
    y = np.array([0, 0, 1, 1])
    r = metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert r["roc_auc"] == 1.0 and r["pr_auc"] == 1.0 and r["recall_at_1fpr"] == 1.0 and r["precision_at_1fpr"] == 1.0
    bins = reliability(np.array([0, 1]), np.array([0.05, 0.95]))
    assert [b["count"] for b in bins] == [1, 1]


def test_grouped_split_has_no_shared_domain(syn):
    from phishscope.evaluate import domains

    urls, y = syn["url"].tolist(), syn["y"].to_numpy()
    fit, cal, test = make_split(urls, y, "grouped")
    d = domains(urls)
    assert not set(d[fit]) & set(d[test])
    assert len(set(fit) | set(cal) | set(test)) == len(y)


def test_full_run_on_synthetic(syn):
    res = run(syn, log=lambda *_: None)
    assert {(r["mode"], r["split"]) for r in res["results"]} == {(m, s) for m in ("raw", "canonical", "host")
                                                                  for s in ("random", "grouped")}
    assert res["grouped_domain_overlap"] == 0
    assert any(r["feature"] == "https + www + no path (combined)" for r in res["leakage"])
    json.dumps(res)


def test_save_load_roundtrip(syn, tmp_path):
    m, X, _ = _fit(syn)
    m.save(tmp_path / "m.pkl")
    assert np.allclose(PhishModel.load(tmp_path / "m.pkl").proba(X), m.proba(X))

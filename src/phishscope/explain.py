"""Per-prediction feature contributions by single-feature substitution.

For each feature we swap the URL's value for the training median and re-score. The change in
the model's log-odds is that feature's contribution. This is model-agnostic, needs no extra
package, and stays on the URL string. It ignores interactions between correlated features,
so read it as "what moved the score", not an exact decomposition.
"""

from __future__ import annotations

import numpy as np

from .features import featurize

LABELS = {
    "url_len": "length of scored string", "host_len": "host length", "path_len": "path length",
    "query_len": "query length", "has_path": "has a path", "path_depth": "path depth",
    "n_query_params": "query parameters", "has_fragment": "has a #fragment",
    "digit_ratio": "share of digits", "host_digit_ratio": "digits in host",
    "special_ratio": "share of special characters", "n_hyphen_host": "hyphens in host",
    "n_at": "'@' characters", "n_pct": "percent-encoding", "n_eq_amp": "'=' and '&' count",
    "n_dots_host": "dots in host", "entropy": "character entropy", "host_entropy": "host entropy",
    "subdomain_depth": "subdomain depth", "ip_host": "host is an IP address",
    "idn_host": "punycode / non-ASCII host", "has_port": "explicit port",
    "suspicious_tokens": "suspicious words (login, verify...)", "tld_generic": "generic TLD",
    "tld_country": "country-code TLD", "tld_new_gtld": "new gTLD", "tld_abused": "often-abused TLD",
    "brand_in_subdomain": "brand word in subdomain", "brand_lookalike": "brand look-alike domain",
    "brand_in_path": "brand word in path", "shortener": "URL shortener",
    "longest_token": "longest token", "n_host_tokens": "host tokens",
    "double_slash_in_path": "'//' inside path", "is_https": "uses https", "has_www": "starts with www",
}


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def contributions(model, url: str) -> tuple[float, list[dict]]:
    """Return (calibrated probability, contributions sorted by absolute size)."""
    x = featurize([url], model.mode)
    base = _logit(model.raw_proba(x))[0]
    probes = np.repeat(x, x.shape[1], axis=0)
    idx = np.arange(x.shape[1])
    probes[idx, idx] = model.reference
    deltas = base - _logit(model.raw_proba(probes))
    out = [
        {"feature": n, "label": LABELS.get(n, n), "value": float(x[0, i]), "contribution": float(deltas[i])}
        for i, n in enumerate(model.names)
    ]
    out.sort(key=lambda d: -abs(d["contribution"]))
    return float(model.proba(x)[0]), out


def explain_text(model, url: str, top: int = 5) -> str:
    p, contrib = contributions(model, url)
    verdict = "likely phishing" if p >= 0.5 else "likely legitimate"
    lines = [f"score {p:.3f}  ({verdict})", "top reasons (log-odds shift vs a typical URL):"]
    for c in [c for c in contrib if abs(c["contribution"]) > 1e-4][:top]:
        arrow = "toward phishing" if c["contribution"] > 0 else "toward legitimate"
        lines.append(f"  {c['contribution']:+.2f}  {c['label']} = {c['value']:.3g}  ({arrow})")
    return "\n".join(lines)

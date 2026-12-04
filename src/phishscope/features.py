"""Lexical URL features. Every function here works on the URL string only.

Nothing in this module resolves, requests or looks up a URL. ``urllib.parse.urlsplit`` is a
pure string parser.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from urllib.parse import urlsplit

# Generic brand words that phishing kits like to borrow. Kept short and hardcoded on purpose.
BRANDS = (
    "paypal", "apple", "icloud", "microsoft", "office365", "outlook", "amazon", "google",
    "netflix", "facebook", "instagram", "whatsapp", "linkedin", "dropbox", "docusign",
    "adobe", "ebay", "wellsfargo", "hsbc", "dhl", "fedex", "usps", "steam", "coinbase",
    "binance", "metamask", "yahoo", "spotify",
)
SUSPICIOUS_TOKENS = (
    "login", "log-in", "signin", "sign-in", "verify", "verification", "secure", "account",
    "update", "confirm", "banking", "password", "webscr", "wallet", "unlock", "suspend",
    "billing", "invoice", "support", "authenticate", "recover", "session", "free", "bonus",
)
GENERIC_TLDS = frozenset({"com", "org", "net", "edu", "gov", "mil", "int"})
# TLDs that show up far more in abuse feeds than in normal traffic (free or very cheap).
ABUSED_TLDS = frozenset({
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "zip", "mov", "buzz", "icu", "cyou", "rest",
    "monster", "click", "link", "work", "support", "live", "shop", "online", "site", "fun",
    "best", "cfd", "sbs", "lol", "quest", "beauty", "hair", "bond", "skin",
})
# Second-level public suffixes, so "a.example.co.uk" has registered domain "example.co.uk".
# Small and hardcoded: no Public Suffix List download.
SECOND_LEVEL = frozenset({
    "co.uk", "org.uk", "ac.uk", "gov.uk", "me.uk", "com.au", "net.au", "org.au", "edu.au",
    "co.jp", "ne.jp", "or.jp", "ac.jp", "co.in", "net.in", "org.in", "ac.in", "gov.in",
    "com.br", "net.br", "org.br", "gov.br", "com.cn", "net.cn", "org.cn", "gov.cn",
    "co.za", "org.za", "com.mx", "com.ar", "com.tr", "co.kr", "or.kr", "com.sg", "com.my",
    "co.nz", "org.nz", "com.hk", "com.tw", "co.id", "or.id", "web.id", "com.pk", "com.ng",
    "com.vn", "com.ph", "co.il", "com.ua", "com.pl", "co.th", "in.th", "com.co", "com.pe",
    "com.eg", "com.sa", "blogspot.com", "github.io", "000webhostapp.com", "herokuapp.com",
    "web.app", "firebaseapp.com", "netlify.app", "vercel.app", "pages.dev", "weebly.com",
    "wixsite.com", "appspot.com", "azurewebsites.net", "cloudfront.net", "ngrok.io",
})
SHORTENERS = frozenset({
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "cutt.ly",
    "rebrand.ly", "shorturl.at", "rb.gy", "t.ly", "tiny.cc", "s.id", "v.gd",
})
IPV4 = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
HEXISH_IP = re.compile(r"^(0x[0-9a-f]+|\d{8,10})$")

# Features that depend on the scheme or a leading "www.". PhiUSIIL builds every legitimate
# URL as https://www.<domain>, so these are dataset artifacts there (see the leakage check).
SCHEME_FEATURES = ("is_https", "has_www")
# Features that only see the path, query or fragment. PhiUSIIL's legitimate URLs never have any.
PATH_FEATURES = ("path_len", "query_len", "has_path", "path_depth", "n_query_params", "has_fragment",
                 "n_eq_amp", "n_pct", "brand_in_path", "double_slash_in_path")
MODES = ("raw", "canonical", "host")


def _with_scheme(url: str) -> str:
    url = url.strip()
    return url if "://" in url[:12] else "http://" + url


def split(url: str) -> tuple[str, str, str, str, str]:
    """Return (scheme, host, path, query, fragment). Never raises on odd input."""
    try:
        p = urlsplit(_with_scheme(url))
        host = (p.hostname or "").lower()
        return p.scheme.lower(), host, p.path, p.query, p.fragment
    except ValueError:
        rest = _with_scheme(url).split("://", 1)[1]
        host = re.split(r"[/?#]", rest, maxsplit=1)[0].lower()
        return "", host.rsplit("@", 1)[-1].split(":")[0], "", "", ""


def canonicalize(url: str) -> str:
    """Drop the scheme, a leading "www." and a trailing slash. Used to strip PhiUSIIL's format artifact."""
    s = url.strip()
    s = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", s)
    s = re.sub(r"^www\d?\.", "", s, flags=re.I)
    return s[:-1] if s.endswith("/") else s


def entropy(s: str) -> float:
    """Shannon entropy in bits per character."""
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def is_ip_host(host: str) -> bool:
    host = host.strip("[]")
    if IPV4.match(host):
        return all(int(o) <= 255 for o in host.split("."))
    return ":" in host or bool(HEXISH_IP.match(host))


def is_idn(host: str) -> bool:
    return "xn--" in host or any(ord(c) > 127 for c in host)


def registered_domain(host: str) -> str:
    """Best-effort registrable domain from a small hardcoded suffix list (no network)."""
    host = host.strip(".").lower()
    if not host or is_ip_host(host):
        return host
    labels = host.split(".")
    if len(labels) >= 3 and ".".join(labels[-2:]) in SECOND_LEVEL:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def tld(host: str) -> str:
    return "" if is_ip_host(host) else host.rsplit(".", 1)[-1]


def subdomain(host: str) -> str:
    reg = registered_domain(host)
    sub = host[: -len(reg)].rstrip(".") if reg and host.endswith(reg) else ""
    return re.sub(r"^www\d?\.?", "", sub)


def subdomain_depth(host: str) -> int:
    sub = subdomain(host)
    return 0 if not sub else sub.count(".") + 1


def tld_class(host: str) -> str:
    t = tld(host)
    if not t:
        return "ip"
    if t in ABUSED_TLDS:
        return "abused"
    if t in GENERIC_TLDS:
        return "generic"
    if len(t) == 2 or t.startswith("xn--"):
        return "country"
    return "new_gtld"


def count_tokens(s: str, tokens: tuple[str, ...]) -> int:
    s = s.lower()
    return sum(1 for t in tokens if t in s)


def brand_in_subdomain(host: str) -> int:
    """A brand word sits left of the registered domain, as in paypal.com.evil.example."""
    sub = subdomain(host)
    return int(any(b in sub for b in BRANDS))


def brand_lookalike_domain(host: str) -> int:
    """The registered domain contains a brand word but is not just brand.tld (paypal-secure.example)."""
    reg = registered_domain(host)
    label = reg.split(".", 1)[0]
    return int(any(b in label and label != b for b in BRANDS))


def brand_in_path(path: str, query: str) -> int:
    s = (path + "?" + query).lower()
    return int(any(b in s for b in BRANDS))


def _ratio(n: int, d: int) -> float:
    return n / d if d else 0.0


def extract(url: str) -> dict[str, float]:
    """All lexical features for one URL string, as a flat name -> number dict."""
    scheme, host, path, query, frag = split(url)
    s = url.strip()
    tclass = tld_class(host)
    digits = sum(c.isdigit() for c in s)
    specials = sum(not c.isalnum() and c not in "/.:" for c in s)
    path_parts = [p for p in path.split("/") if p]
    host_tokens = [t for t in re.split(r"[.-]", host) if t]
    all_tokens = [t for t in re.split(r"[^A-Za-z0-9]", s) if t]
    return {
        "is_https": float(scheme == "https"),
        "has_www": float(host.startswith("www")),
        "url_len": float(len(s)),
        "host_len": float(len(host)),
        "path_len": float(len(path)),
        "query_len": float(len(query)),
        "has_path": float(len(path.strip("/")) > 0),
        "path_depth": float(len(path_parts)),
        "n_query_params": float(len([q for q in re.split(r"[&;]", query) if q])),
        "has_fragment": float(bool(frag)),
        "digit_ratio": _ratio(digits, len(s)),
        "host_digit_ratio": _ratio(sum(c.isdigit() for c in host), len(host)),
        "special_ratio": _ratio(specials, len(s)),
        "n_hyphen_host": float(host.count("-")),
        "n_at": float(s.count("@")),
        "n_pct": float(s.count("%")),
        "n_eq_amp": float(s.count("=") + s.count("&")),
        "n_dots_host": float(host.count(".")),
        "entropy": entropy(s),
        "host_entropy": entropy(host),
        "subdomain_depth": float(subdomain_depth(host)),
        "ip_host": float(is_ip_host(host)),
        "idn_host": float(is_idn(host)),
        "has_port": float(bool(re.search(r"^[^/]*://[^/@]*:\d+", _with_scheme(s)))),
        "suspicious_tokens": float(count_tokens(s, SUSPICIOUS_TOKENS)),
        "tld_generic": float(tclass == "generic"),
        "tld_country": float(tclass == "country"),
        "tld_new_gtld": float(tclass == "new_gtld"),
        "tld_abused": float(tclass == "abused"),
        "brand_in_subdomain": float(brand_in_subdomain(host)),
        "brand_lookalike": float(brand_lookalike_domain(host)),
        "brand_in_path": float(brand_in_path(path, query)),
        "shortener": float(registered_domain(host) in SHORTENERS or host in SHORTENERS),
        "longest_token": float(max((len(t) for t in all_tokens), default=0)),
        "n_host_tokens": float(len(host_tokens)),
        "double_slash_in_path": float("//" in path),
    }


FEATURE_NAMES = tuple(extract("http://a.example.com").keys())


def feature_names(mode: str = "host") -> list[str]:
    """Feature columns per mode.

    raw: everything. canonical: no scheme or www features. host: also no path or query features.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    drop = () if mode == "raw" else SCHEME_FEATURES + (PATH_FEATURES if mode == "host" else ())
    return [f for f in FEATURE_NAMES if f not in drop]


def prepare(url: str, mode: str) -> str:
    """The string a mode actually featurizes."""
    if mode == "raw":
        return url
    s = canonicalize(url)
    if mode == "host":
        s = re.split(r"[/?#]", s, maxsplit=1)[0]
    return "http://" + s


def featurize(urls, mode: str = "host"):
    """Feature matrix (float32 numpy array) for an iterable of URL strings."""
    import numpy as np

    names = feature_names(mode)
    urls = list(urls)
    out = np.empty((len(urls), len(names)), dtype=np.float32)
    for i, u in enumerate(urls):
        f = extract(prepare(str(u), mode))
        out[i] = [f[n] for n in names]
    return out

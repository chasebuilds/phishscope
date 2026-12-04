import math

import pytest

from phishscope import features as F
from phishscope.defang import defang, refang


def test_split_handles_missing_scheme_and_bad_input():
    assert F.split("example.com/a?b=1#c") == ("http", "example.com", "/a", "b=1", "c")
    assert F.split("http://[bad/")[1] == "[bad"  # malformed IPv6 must not raise


@pytest.mark.parametrize("host,reg", [
    ("www.example.com", "example.com"),
    ("a.b.example.co.uk", "example.co.uk"),
    ("paypal.com.secure.example.net", "example.net"),
    ("192.0.2.7", "192.0.2.7"),
    ("someone.github.io", "someone.github.io"),
])
def test_registered_domain(host, reg):
    assert F.registered_domain(host) == reg


def test_subdomain_depth_ignores_www():
    assert F.subdomain_depth("www.example.com") == 0
    assert F.subdomain_depth("a.b.example.com") == 2


def test_entropy():
    assert F.entropy("") == 0
    assert F.entropy("aaaa") == 0
    assert math.isclose(F.entropy("ab"), 1.0)


def test_ip_and_idn_flags():
    assert F.is_ip_host("198.51.100.23")
    assert not F.is_ip_host("999.1.1.1")
    assert F.is_ip_host("[2001:db8::1]")
    assert F.is_idn("xn--pple-43d.example")
    assert not F.is_idn("apple.example")


@pytest.mark.parametrize("host,cls", [
    ("example.com", "generic"), ("example.de", "country"), ("example.xyz", "abused"),
    ("example.museum", "new_gtld"), ("192.0.2.1", "ip"),
])
def test_tld_class(host, cls):
    assert F.tld_class(host) == cls


def test_brand_heuristics():
    assert F.brand_in_subdomain("paypal.com.login.example.com") == 1
    assert F.brand_in_subdomain("paypal.com") == 0
    assert F.brand_lookalike_domain("paypal-secure.example") == 1
    assert F.brand_lookalike_domain("paypal.com") == 0


def test_extract_on_handwritten_urls():
    bad = F.extract("http://paypal.com.verify-login.example.com/webscr/login.php?cmd=x&id=1")
    good = F.extract("https://www.example.org")
    assert bad["suspicious_tokens"] >= 2 and bad["brand_in_subdomain"] == 1 and bad["n_query_params"] == 2
    assert good["is_https"] == 1 and good["has_www"] == 1 and good["has_path"] == 0 and good["subdomain_depth"] == 0
    assert F.extract("http://198.51.100.9:8080/x")["ip_host"] == 1
    assert F.extract("http://198.51.100.9:8080/x")["has_port"] == 1
    assert F.extract(refang("hxxps://bit[.]ly/abc"))["shortener"] == 1
    assert F.extract("http://xn--80ak6aa92e.example/")["idn_host"] == 1
    assert set(bad) == set(F.FEATURE_NAMES)


def test_canonical_and_host_modes_drop_artifacts():
    assert F.canonicalize("https://www.example.com/") == "example.com"
    assert "is_https" not in F.feature_names("canonical")
    assert "path_len" not in F.feature_names("host")
    a = F.featurize(["https://www.example.com"], "host")
    b = F.featurize(["http://example.com/some/path?q=1"], "host")
    assert (a == b).all()
    with pytest.raises(ValueError):
        F.feature_names("nope")


def test_defang_roundtrip():
    u = "http://login.example.com/a.b"
    d = defang(u)
    assert d == "hxxp://login[.]example[.]com/a.b"
    assert refang(d) == u

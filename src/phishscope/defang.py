"""Defang URLs for display (hxxp, [.]) and refang them back into plain strings for scoring."""

from __future__ import annotations

import re


def defang(url: str) -> str:
    s = re.sub(r"^http", "hxxp", url.strip(), flags=re.I)
    m = re.match(r"^([a-zA-Z]+://)?([^/?#]*)(.*)$", s)
    scheme, host, rest = m.group(1) or "", m.group(2), m.group(3)
    return scheme + host.replace(".", "[.]") + rest


def refang(url: str) -> str:
    s = url.strip().replace("[.]", ".").replace("(.)", ".")
    return re.sub(r"^hxxp", "http", s, flags=re.I)

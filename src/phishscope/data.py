"""Load URL strings and labels. Target is 1 = phishing (PhiUSIIL itself uses 1 = legitimate)."""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

DEFAULT_CSV = Path("data/raw/PhiUSIIL_Phishing_URL_Dataset.csv")
# Precomputed PhiUSIIL columns read only for the leakage audit. The model never uses them.
AUDIT_COLUMNS = ("URLSimilarityIndex", "IsHTTPS", "LineOfCode", "NoOfExternalRef", "HasSocialNet",
                 "HasCopyrightInfo", "HasDescription", "NoOfImage")


def load_phiusiil(path: str | Path = DEFAULT_CSV, max_rows: int | None = None, seed: int = 0,
                  audit: bool = False) -> pd.DataFrame:
    cols = ["URL", "label", *(AUDIT_COLUMNS if audit else ())]
    df = pd.read_csv(path, usecols=cols)
    df = df.rename(columns={"URL": "url"})
    df["y"] = (1 - df.pop("label")).astype("int8")
    df = df.drop_duplicates("url").reset_index(drop=True)
    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=seed).reset_index(drop=True)
    return df


_WORDS = ("river", "maple", "studio", "garden", "harbor", "pixel", "summit", "cedar", "atlas",
          "orbit", "lumen", "nova", "piper", "quartz", "willow", "ember", "falcon", "meadow")
_BRANDS = ("paypal", "apple", "microsoft", "amazon", "netflix", "dhl")
_BAD = ("login", "verify", "secure", "account", "update", "signin")


def synthetic(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """A tiny labeled set of made-up URLs on reserved names (.example, .test), for tests and CI."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        if i % 2 == 0:
            host = f"{rng.choice(_WORDS)}{rng.choice(_WORDS)}{rng.randint(0, 99) if rng.random() < .1 else ''}.example"
            path = rng.choice(["", "/", "/about", "/blog/post-" + str(rng.randint(1, 500)), "/shop/item"])
            scheme = "https" if rng.random() < .8 else "http"
            rows.append((f"{scheme}://{'www.' if rng.random() < .5 else ''}{host}{path}", 0))
        else:
            b, t = rng.choice(_BRANDS), rng.choice(_BAD)
            kind = rng.random()
            if kind < .35:
                host = f"{b}.com.{t}-{rng.randint(100, 9999)}.{rng.choice(_WORDS)}.test"
            elif kind < .65:
                host = f"{b}-{t}{rng.randint(1, 99)}.test"
            elif kind < .8:
                host = f"192.0.2.{rng.randint(1, 254)}"
            else:
                host = f"{rng.choice(_WORDS)}{rng.randint(1000, 99999)}.test"
            path = f"/{t}/{rng.choice(['index.php', 'auth.html', 'wp-admin/x.php'])}"
            q = f"?id={rng.getrandbits(48):x}&session={rng.getrandbits(32):x}" if rng.random() < .6 else ""
            rows.append((f"{rng.choice(['http', 'https'])}://{host}{path}{q}", 1))
    # A few label flips so calibration has something to do.
    rows = [(u, 1 - y if rng.random() < .04 else y) for u, y in rows]
    return pd.DataFrame(rows, columns=["url", "y"]).astype({"y": "int8"})

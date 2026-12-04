"""Download the PhiUSIIL Phishing URL Dataset (UCI id 967, CC BY 4.0) into data/raw/.

Only the public zip of URL strings and labels is fetched. Nothing in the dataset is ever
resolved or visited. The zip is checked against a pinned sha256 before it is extracted.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
SHA256 = "0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
CSV_NAME = "PhiUSIIL_Phishing_URL_Dataset.csv"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    zpath = RAW / "phiusiil.zip"
    if not zpath.exists():
        print(f"downloading {URL}")
        req = urllib.request.Request(URL, headers={"User-Agent": "phishscope-fetch/0.1"})
        with urllib.request.urlopen(req, timeout=300) as r, zpath.open("wb") as out:
            while chunk := r.read(1 << 20):
                out.write(chunk)
    digest = sha256_of(zpath)
    if digest != SHA256:
        print(f"sha256 mismatch: got {digest}, expected {SHA256}", file=sys.stderr)
        return 1
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if not names:
            print("no csv in archive", file=sys.stderr)
            return 1
        (RAW / CSV_NAME).write_bytes(z.read(names[0]))
    print(f"ok: {RAW / CSV_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

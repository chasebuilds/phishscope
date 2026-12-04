"""phishscope train | eval | explain "<url>". Works on URL strings only, never on the network."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from .data import AUDIT_COLUMNS, DEFAULT_CSV, load_phiusiil, synthetic
from .defang import refang
from .evaluate import domains, run
from .explain import contributions, explain_text
from .features import MODES, featurize
from .model import PhishModel

DEFAULT_MODEL = Path("models/phishscope.pkl")


def _load(args, audit: bool = False):
    if args.synthetic:
        return synthetic(n=args.synthetic, seed=args.seed), ()
    path = Path(args.data)
    if not path.exists():
        sys.exit(f"dataset not found at {path}. Run: python scripts/fetch_data.py (or pass --synthetic N)")
    return load_phiusiil(path, args.max_rows, args.seed, audit=audit), (AUDIT_COLUMNS if audit else ())


def cmd_train(args) -> int:
    df, _ = _load(args)
    urls, y = df["url"].tolist(), df["y"].to_numpy()
    X = featurize(urls, args.mode)
    fit, cal = next(GroupShuffleSplit(1, test_size=0.15, random_state=args.seed).split(X, y, domains(urls)))
    model = PhishModel(mode=args.mode).fit(X[fit], y[fit], X[cal], y[cal], args.seed)
    model.meta = {"rows": len(urls), "source": "synthetic" if args.synthetic else "PhiUSIIL", "mode": args.mode}
    model.save(args.model)
    print(f"trained on {len(fit)} rows, calibrated on {len(cal)} (grouped by domain); saved {args.model}")
    return 0


def cmd_eval(args) -> int:
    from .report import render

    df, audit_cols = _load(args, audit=not args.synthetic)
    res = run(df, seed=args.seed, audit_cols=audit_cols)
    res["source"] = "synthetic" if args.synthetic else "PhiUSIIL"
    if args.model and Path(args.model).exists():
        model = PhishModel.load(args.model)
    else:
        urls, y = df["url"].tolist(), df["y"].to_numpy()
        X = featurize(urls, "host")
        fit, cal = next(GroupShuffleSplit(1, test_size=0.15, random_state=args.seed).split(X, y, domains(urls)))
        model = PhishModel().fit(X[fit], y[fit], X[cal], y[cal], args.seed)
    from .report import EXAMPLE_URLS

    res["examples"] = [{"url": u, "score": s, "contrib": c[:6]}
                       for u in EXAMPLE_URLS for s, c in [contributions(model, u)]]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (out / "report.html").write_text(render(res), encoding="utf-8")
    print(f"wrote {out / 'results.json'} and {out / 'report.html'}")
    return 0


def cmd_explain(args) -> int:
    path = Path(args.model)
    if not path.exists():
        sys.exit(f"no model at {path}. Run: phishscope train")
    model = PhishModel.load(path)
    url = refang(args.url)
    if args.json:
        p, c = contributions(model, url)
        print(json.dumps({"score": p, "reasons": c[: args.top]}, indent=1))
    else:
        print(explain_text(model, url, args.top))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="phishscope", description="Lexical phishing URL classifier.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--data", default=str(DEFAULT_CSV), help="PhiUSIIL CSV path")
        p.add_argument("--synthetic", type=int, default=0, metavar="N", help="use N synthetic URLs instead")
        p.add_argument("--max-rows", type=int, default=None, help="subsample to this many rows")
        p.add_argument("--seed", type=int, default=0)

    t = sub.add_parser("train", help="train and save the calibrated model")
    common(t)
    t.add_argument("--mode", choices=MODES, default="host")
    t.add_argument("--model", default=str(DEFAULT_MODEL))
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("eval", help="random vs grouped evaluation, leakage audit, HTML report")
    common(e)
    e.add_argument("--out", default="reports")
    e.add_argument("--model", default=str(DEFAULT_MODEL), help="model used for the example explanations")
    e.set_defaults(func=cmd_eval)

    x = sub.add_parser("explain", help="score one URL string and print the top reasons")
    x.add_argument("url")
    x.add_argument("--model", default=str(DEFAULT_MODEL))
    x.add_argument("--top", type=int, default=5)
    x.add_argument("--json", action="store_true")
    x.set_defaults(func=cmd_explain)

    args = ap.parse_args(argv)
    np.seterr(all="ignore")
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

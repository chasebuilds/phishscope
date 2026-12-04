"""Self-contained frosted-glass HTML report with inline SVG charts. No images, no external scripts."""

from __future__ import annotations

import html
from importlib.resources import files

from .defang import defang, refang
from .evaluate import pick
from .features import feature_names

# Stored defanged on purpose; refanged only in memory for scoring. Reserved names only.
EXAMPLE_URLS_DEFANGED = (
    "hxxp://paypal[.]com[.]secure-login[.]example[.]com/webscr/verify.php?cmd=update&id=8842",
    "hxxp://198[.]51[.]100[.]23/office365/login.html",
    "hxxps://amazon-billing-update[.]test/signin?session=9f2c1e",
    "hxxp://xn--pple-43d[.]example[.]net/account/unlock",
    "hxxps://www[.]example[.]org",
    "hxxps://docs[.]example[.]com/guide/install",
    "hxxps://bit[.]ly/3exampl",
)
EXAMPLE_URLS = tuple(refang(u) for u in EXAMPLE_URLS_DEFANGED)

COLORS = {"hgb": "var(--good)", "iso": "var(--ink-2)", "raw": "var(--warn)", "logreg": "var(--me)"}
NAMES = {"hgb": "HGB + sigmoid", "iso": "HGB + isotonic", "raw": "HGB uncalibrated", "logreg": "Logistic baseline"}


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def f3(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def pct(x) -> str:
    return f"{100 * x:.1f}%"


def reliability_svg(curves: dict, title: str) -> str:
    w, pad = 300, 34
    s = w - 2 * pad

    def xy(px, py):
        return pad + px * s, w - pad - py * s

    parts = [f'<svg viewBox="0 0 {w} {w}" role="img" aria-label="{esc(title)}" style="width:100%;max-width:360px;height:auto">',
             f'<rect x="{pad}" y="{pad}" width="{s}" height="{s}" fill="none" stroke="var(--ink-3)" stroke-width="1"/>']
    for t in (0.25, 0.5, 0.75):
        x, _ = xy(t, 0)
        _, y = xy(0, t)
        parts.append(f'<line x1="{x}" y1="{pad}" x2="{x}" y2="{w - pad}" stroke="var(--ink-3)" stroke-opacity=".35" stroke-dasharray="2 4"/>')
        parts.append(f'<line x1="{pad}" y1="{y}" x2="{w - pad}" y2="{y}" stroke="var(--ink-3)" stroke-opacity=".35" stroke-dasharray="2 4"/>')
    for t in (0, 0.5, 1):
        x, _ = xy(t, 0)
        _, y = xy(0, t)
        parts.append(f'<text x="{x}" y="{w - pad + 14}" font-size="10" text-anchor="middle" fill="var(--ink-2)">{t:g}</text>')
        parts.append(f'<text x="{pad - 6}" y="{y + 3}" font-size="10" text-anchor="end" fill="var(--ink-2)">{t:g}</text>')
    x0, y0 = xy(0, 0)
    x1, y1 = xy(1, 1)
    parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="var(--ink)" stroke-opacity=".45" stroke-dasharray="4 4"/>')
    for key in ("logreg", "raw", "iso", "hgb"):
        pts = [xy(b["mean_pred"], b["frac_pos"]) for b in curves.get(key, [])]
        if not pts:
            continue
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        parts.append(f'<polyline points="{d}" fill="none" stroke="{COLORS[key]}" stroke-width="2.2" stroke-linejoin="round"/>')
        for (x, y), b in zip(pts, curves[key], strict=True):
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{COLORS[key]}"><title>{NAMES[key]}: '
                         f'predicted {b["mean_pred"]:.2f}, observed {b["frac_pos"]:.2f}, n={b["count"]}</title></circle>')
    parts.append(f'<text x="{w / 2}" y="{w - 4}" font-size="10.5" text-anchor="middle" fill="var(--ink-2)">predicted probability</text>')
    parts.append(f'<text x="10" y="{w / 2}" font-size="10.5" text-anchor="middle" fill="var(--ink-2)" transform="rotate(-90 10 {w / 2})">observed phishing rate</text>')
    parts.append("</svg>")
    return "".join(parts)


def contrib_svg(contrib: list[dict]) -> str:
    rows = contrib[:6]
    w, rh, lab = 460, 24, 210
    h = rh * len(rows) + 8
    mx = max((abs(c["contribution"]) for c in rows), default=1) or 1
    mid = lab + (w - lab) / 2
    half = (w - lab) / 2 - 40
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="feature contributions" style="width:100%;height:auto">',
           f'<line x1="{mid}" y1="0" x2="{mid}" y2="{h}" stroke="var(--ink-3)"/>']
    for i, c in enumerate(rows):
        y = 4 + i * rh
        v = c["contribution"]
        bw = abs(v) / mx * half
        x = mid if v >= 0 else mid - bw
        col = "var(--bad)" if v > 0 else "var(--good)"
        out.append(f'<text x="0" y="{y + 15}" font-size="11.5" fill="var(--ink)">{esc(c["label"])} = {c["value"]:.3g}</text>')
        out.append(f'<rect x="{x:.1f}" y="{y + 4}" width="{max(bw, 1):.1f}" height="14" rx="3" fill="{col}"/>')
        tx = x + bw + 4 if v >= 0 else x - 4
        anchor = "start" if v >= 0 else "end"
        out.append(f'<text x="{tx:.1f}" y="{y + 15}" font-size="10.5" text-anchor="{anchor}" fill="var(--ink-2)">{v:+.2f}</text>')
    out.append("</svg>")
    return "".join(out)


def _results_table(results) -> str:
    rows = []
    for r in results:
        if r["model"] == "HGB uncalibrated":
            continue
        rows.append(f'<tr><td>{esc(r["mode"])}</td><td>{esc(r["split"])}</td><td>{esc(r["model"])}</td>'
                    f'<td class="n num">{f3(r["pr_auc"])}</td><td class="n num">{f3(r["roc_auc"])}</td>'
                    f'<td class="n num">{f3(r["precision_at_1fpr"])}</td><td class="n num">{f3(r["recall_at_1fpr"])}</td>'
                    f'<td class="n num">{r["brier"]:.4f}</td></tr>')
    return ('<div class="scroll"><table><thead><tr><th>Features</th><th>Split</th><th>Model</th><th class="n">PR-AUC</th>'
            '<th class="n">ROC-AUC</th><th class="n">Precision @1% FPR</th><th class="n">Recall @1% FPR</th>'
            f'<th class="n">Brier</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def _leak_table(leak) -> str:
    rows = []
    for r in leak[:14]:
        pill = '<span class="pill bad">flagged</span>' if r["flag"] else '<span class="pill flat">ok</span>'
        rows.append(f'<tr><td>{esc(r["feature"])}<br><small style="color:var(--ink-3)">{esc(r["source"])}</small></td>'
                    f'<td class="n num">{f3(r["auc"])}</td><td class="n num">{f3(r["tree_auc"])}</td>'
                    f'<td class="n num">{r["rate_phish"]:.3g}</td><td class="n num">{r["rate_legit"]:.3g}</td><td>{pill}</td></tr>')
    return ('<div class="scroll"><table><thead><tr><th>Feature</th><th class="n">AUC alone</th><th class="n">1-feature tree AUC</th>'
            f'<th class="n">Mean (phish)</th><th class="n">Mean (legit)</th><th></th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def render(res: dict) -> str:
    css = files("phishscope").joinpath("style.css").read_text(encoding="utf-8")
    R = res["results"]
    best = pick(R, "raw", "random")
    canon = pick(R, "canonical", "grouped")
    honest = pick(R, "host", "grouped")
    drop = best["pr_auc"] - honest["pr_auc"]
    rec_drop = best["recall_at_1fpr"] - honest["recall_at_1fpr"]
    flagged = [r for r in res["leakage"] if r["flag"]]
    src = res.get("source", "PhiUSIIL")

    art_rows = "".join(f'<tr><td>{esc(a["check"])}</td><td class="n num">{pct(a["phish"])}</td><td class="n num">{pct(a["legit"])}</td></tr>'
                       for a in res["artifacts"])
    examples = "".join(
        f'<section class="card panel-card"><div class="row-head"><h2 style="word-break:break-all">{esc(defang(e["url"]))}</h2>'
        f'<span class="pill {"bad" if e["score"] >= 0.5 else "good"}">score {e["score"]:.3f}</span></div>{contrib_svg(e["contrib"])}</section>'
        for e in res.get("examples", []))

    overview = f"""
<div class="head"><div><h1>How good is a URL-only phishing classifier, honestly?</h1>
<p class="sub">Gradient boosting on {len(feature_names("raw"))} lexical features of the URL string, calibrated with a sigmoid (Platt) map fitted on a held-out fold. The easy setup scores near-perfect because of how the dataset was built. Removing that artifact and splitting by registered domain shows what is left.</p></div>
<span class="tag">{esc(src)}, {res["n_rows"]:,} URLs</span></div>
<div class="tiles">
<div class="card lift tile"><span class="lbl">PR-AUC, easy setup</span><span class="big num">{best["pr_auc"]:.3f}</span><span class="pill warn">random split, raw URLs</span></div>
<div class="card lift tile"><span class="lbl">PR-AUC, no scheme or www</span><span class="big num">{canon["pr_auc"]:.3f}</span><span class="pill warn">grouped, path still leaks</span></div>
<div class="card lift tile solid"><span class="lbl">PR-AUC, honest setup</span><span class="big num">{honest["pr_auc"]:.3f}</span><span class="note">host only, grouped by domain</span></div>
<div class="card lift tile"><span class="lbl">Recall at 1% FPR</span><span class="big num">{pct(honest["recall_at_1fpr"])}</span><span class="pill {"bad" if rec_drop > 0.02 else "flat"}">{100 * rec_drop:.1f} pts below easy</span></div>

</div>
<section class="card panel-card solid-read"><h2>All results (test split)</h2>{_results_table(R)}
<p class="hint">"raw" featurizes the URL as given; "canonical" strips https:// and www. first; "host" also drops the path and query, so both classes are compared on the same footing (PhiUSIIL legitimate URLs never have a path). {len(flagged)} single signals were flagged as leaky (see Leakage). Grouped split: no registered domain appears in both train and test ({res["grouped_domain_overlap"]} shared). In the random split {pct(res["random_test_rows_with_seen_domain"])} of test rows have a domain seen in training. PR-AUC drop, easy to honest: {drop:.3f}.</p></section>"""

    calib = f"""
<div class="head"><div><h1>Calibration</h1><p class="sub">Points near the dashed diagonal mean "a score of 0.8 is phishing about 80% of the time". Both maps were fitted on a fold the boosting model never trained on (grouped by domain in the grouped split). Isotonic is shown for comparison: its step function creates ties, which costs a little PR-AUC, so sigmoid is the default.</p></div></div>
<div class="legend" style="margin-bottom:8px"><span><i class="sw" style="--c:var(--good)"></i>HGB + sigmoid</span><span><i class="sw" style="--c:var(--ink-2)"></i>HGB + isotonic</span><span><i class="sw" style="--c:var(--warn)"></i>HGB uncalibrated</span><span><i class="sw" style="--c:var(--me)"></i>Logistic baseline</span></div>
<div class="grid2">
<section class="card panel-card"><h2>Honest setup (host only, grouped). Brier {honest["brier"]:.4f}</h2>{reliability_svg(res["reliability"]["host/grouped"], "reliability, host grouped")}</section>
<section class="card panel-card"><h2>Easy setup (raw, random). Brier {best["brier"]:.4f}</h2>{reliability_svg(res["reliability"]["raw/random"], "reliability, raw random")}</section>
</div>"""

    leak = f"""
<div class="head"><div><h1>Leakage check</h1><p class="sub">Each feature scored alone. Anything with an AUC of 0.95 or more by itself is flagged: a single feature should not separate phishing from legitimate that well in real traffic.</p></div></div>
<div class="grid2">
<section class="card panel-card solid-read"><h2>Single-feature power</h2>{_leak_table(res["leakage"])}</section>
<section class="card panel-card"><h2>The https://www. artifact</h2>
<div class="scroll"><table><thead><tr><th>URL shape</th><th class="n">Phishing</th><th class="n">Legitimate</th></tr></thead><tbody>{art_rows}</tbody></table></div>
<p style="margin-top:12px">Every legitimate URL in PhiUSIIL is a bare homepage written as https://www.&lt;domain&gt;. A model can learn "has a path" or "no www" instead of anything about phishing. The canonical mode strips the scheme and www, but "has a path" still leaks: any URL with a path looks like phishing to it. The host mode looks at the hostname alone, which is the only part both classes share. The single-feature table misses this because the leak is a combination: no single flag is near-perfect, but the three together are.</p>
<p>PhiUSIIL also ships precomputed columns such as URLSimilarityIndex. They are read here only to audit them and are never used as model input.</p></section></div>"""

    expl = f"""
<div class="head"><div><h1>Why a URL was flagged</h1><p class="sub">Bars show how much each feature moved the log-odds compared with a typical training URL (red pushes toward phishing, green toward legitimate). Hand-written examples on reserved names, shown defanged, scored by the default host-only model, so path words do not count.</p></div></div>
<div class="grid2">{examples}</div>"""

    notes = """
<div class="head"><div><h1>Drift and limits</h1></div></div>
<div class="grid2">
<section class="card panel-card"><h2>Drift</h2><p>PhiUSIIL has no per-URL collection dates, so no temporal split was possible; the grouped-by-domain split is the stand-in. Phishing URLs change quickly: cheap TLDs rotate, kits move to free hosting and site builders, and brand targets follow the news. Expect the score to decay. Retrain on fresh labeled URLs, and watch the share of URLs scoring above the threshold week to week.</p></section>
<section class="card panel-card"><h2>Known failure modes</h2><ol class="steps"><li>Compromised legitimate sites: the domain is old and clean, only the path looks odd.</li><li>URL shorteners and redirectors hide the real destination; the string alone says little.</li><li>Phishing on big shared hosts (cloud storage, form builders) borrows a trusted domain.</li><li>Clean-looking phishing hosts with no brand word and no path.</li><li>Legitimate long, tracking-heavy URLs look suspicious; PhiUSIIL never shows the model any.</li></ol></section>
</div>"""

    views = {"overview": ("Overview", overview), "calibration": ("Calibration", calib), "leakage": ("Leakage", leak),
             "explain": ("Explanations", expl), "notes": ("Drift + limits", notes)}
    sections = "".join(f'<div class="view" data-v="{k}"{"" if k == "overview" else " hidden"}>{body}</div>' for k, (_, body) in views.items())
    cur = ' aria-current="page"'
    dock = "".join(f'<button type="button" data-view="{k}"{cur if k == "overview" else ""}>{label}</button>'
                   for k, (label, _) in views.items())
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>phishscope report</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Onest:wght@400;500;600;700&family=Geist+Mono:wght@400;500&display=swap">
<style>{css}
.view[hidden] {{ display: none }}
</style></head><body>
<div class="room" aria-hidden="true"><i class="panel"></i><i class="shelf"></i><i class="window"></i><i class="lamp"></i><i class="sofa"></i><i class="plant"></i><i class="table"></i></div>
<div class="app">
<header class="bar glass"><div class="who"><b>PS</b><span>phishscope</span></div>
<div class="mid"><span class="orb" aria-hidden="true"></span>Phishing URL classifier, string features only</div>
<span class="chip">{esc(src)} (CC BY 4.0)</span></header>
<main class="stage glass" id="stage">{sections}</main></div>
<nav class="dock glass" aria-label="Views">{dock}</nav>
<script>
const btns = document.querySelectorAll(".dock button"), views = document.querySelectorAll(".view");
function show(v) {{
  if (![...views].some(x => x.dataset.v === v)) v = "overview";
  views.forEach(x => x.hidden = x.dataset.v !== v);
  btns.forEach(b => b.dataset.view === v ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current"));
}}
btns.forEach(b => b.addEventListener("click", () => {{ show(b.dataset.view); try {{ history.replaceState(null, "", "#" + b.dataset.view) }} catch (_) {{}} scrollTo({{top: 0}}) }}));
show(location.hash.slice(1));
</script></body></html>
"""

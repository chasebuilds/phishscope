# phishscope

A phishing URL classifier that only looks at the URL string, with an evaluation that tries hard not to fool itself.

It never resolves, requests, screenshots or looks up a URL. No DNS, no WHOIS, no page fetching. Every feature is a pure function of the string.

The short version of the result: on the public PhiUSIIL dataset a URL-string model scores **PR-AUC 0.999** with a random split. That number is mostly a dataset artifact. Once the artifact is removed and no registered domain is shared between train and test, the same model scores **PR-AUC 0.843** and catches **54% of phishing at a 1% false-positive rate**.

## Pipeline

```mermaid
flowchart LR
  A[PhiUSIIL CSV<br/>URL + label only] --> B[dedupe<br/>235,370 URLs]
  B --> C{feature mode}
  C -->|raw| D[36 lexical features]
  C -->|canonical: strip scheme + www| D
  C -->|host: hostname only| D
  D --> E{split}
  E -->|random 80/20| F[fit / calibration / test]
  E -->|grouped by registered domain| F
  F --> G[HistGradientBoosting]
  G --> H[sigmoid calibration<br/>on held-out fold]
  F --> I[logistic regression baseline]
  H --> J[PR-AUC, ROC-AUC,<br/>precision + recall at 1% FPR, Brier]
  I --> J
  B --> K[leakage audit<br/>single-feature AUC]
  H --> L[explain: per-feature<br/>log-odds contributions]
  J --> M[glass HTML report<br/>inline SVG]
  K --> M
  L --> M
```

## Results

Test split, PhiUSIIL, 235,370 unique URLs (42.7% phishing), seed 0. Main model: HistGradientBoosting with a sigmoid calibration map fitted on a held-out fold. The grouped split keeps every registered domain on one side; in the random split, 22.9% of test rows have a domain that also appears in training.

| Features | Split | Model | PR-AUC | ROC-AUC | Precision @1% FPR | Recall @1% FPR | Brier |
|---|---|---|---|---|---|---|---|
| raw | random | HGB + sigmoid | 0.999 | 0.998 | 0.989 | 0.996 | 0.0021 |
| raw | grouped | HGB + sigmoid | 0.999 | 0.998 | 0.985 | 0.996 | 0.0021 |
| canonical | random | HGB + sigmoid | 0.920 | 0.904 | 0.982 | 0.732 | 0.0938 |
| canonical | grouped | HGB + sigmoid | 0.895 | 0.888 | 0.977 | 0.686 | 0.0998 |
| host | random | HGB + sigmoid | 0.888 | 0.869 | 0.979 | 0.627 | 0.1186 |
| **host** | **grouped** | **HGB + sigmoid** | **0.843** | **0.839** | **0.972** | **0.540** | **0.1335** |
| host | grouped | HGB + isotonic | 0.823 | 0.837 | 0.977 | 0.525 | 0.1354 |
| host | grouped | HGB uncalibrated | 0.843 | 0.839 | 0.972 | 0.540 | 0.1318 |
| host | grouped | logistic baseline | 0.815 | 0.810 | 0.968 | 0.476 | 0.1461 |

- **raw**: the URL as given. **canonical**: `https://` and a leading `www.` removed first. **host**: only the hostname, no path or query.
- **Drop from the easy setup (raw, random) to the honest one (host, grouped):** PR-AUC 0.999 to 0.843 (-0.156), recall at 1% FPR 99.6% to 54.0% (-45.7 points).
- **Drop from the random to the grouped split alone:** -0.000 (raw), -0.025 (canonical), -0.045 (host) PR-AUC. Domain overlap matters once the artifact is gone.
- Precision at 1% FPR depends on the 42.7% phishing share in this dataset. In real traffic, where phishing is rare, precision at the same threshold would be far lower. Recall at 1% FPR transfers better.
- **Calibration:** HGB trained with log-loss is already close to calibrated. On the grouped split, the sigmoid map was fitted on a calibration fold with a different domain mix, so it does not improve the Brier score (0.1335 vs 0.1318 uncalibrated). Isotonic does slightly worse and its steps add ties, which costs PR-AUC. Sigmoid is kept as the default because it preserves the ranking and gives a fitted, checkable map. The reliability diagram is in the report.
- Gradient boosting beats the logistic baseline by about 0.03 PR-AUC and 6 recall points in the honest setup.

The full report, with the reliability diagrams, the leakage table and example explanations, is in [`examples/sample_report.html`](examples/sample_report.html).

## Leakage discussion

The leakage check scores every feature alone (direction-free ROC-AUC, plus a one-feature boosted model on the test split) and flags anything at 0.95 or above. It also audits a few of the precomputed PhiUSIIL columns, which phishscope never uses as input.

| Signal | AUC alone | Flagged |
|---|---|---|
| `URLSimilarityIndex` (PhiUSIIL column) | 0.996 | yes |
| https + www + no path, combined (URL shape) | 0.995 | yes |
| `LineOfCode` (PhiUSIIL column, page-based) | 0.990 | yes |
| `NoOfExternalRef` (PhiUSIIL column, page-based) | 0.988 | yes |
| `NoOfImage` (PhiUSIIL column, page-based) | 0.980 | yes |
| `path_len` (phishscope) | 0.799 | no |
| `has_www` (phishscope) | 0.791 | no |
| `is_https` (phishscope) | 0.757 | no |

What is going on:

1. **Every legitimate URL in PhiUSIIL has the same shape**: `https://www.<domain>` with no path. 100% of legitimate rows match all three; only 1.0% of phishing rows do. No single phishscope feature is near-perfect, which is why a plain per-feature check misses it, but the combination is: the raw model reaches 0.999 by learning "is this a bare https://www homepage". That is a fact about how the dataset was assembled, not about phishing.
2. **`URLSimilarityIndex` is near-perfect by itself.** It is a score the dataset authors derived by comparing each URL with their legitimate list, so it encodes the label. Page-based columns (`LineOfCode`, `NoOfExternalRef`, `NoOfImage`) also separate the classes almost perfectly, because a homepage of a popular site is a very different page from a phishing kit. None of these are used here.
3. **Domain overlap.** With a random split, 22.9% of test rows share a registered domain with training rows, so the model partly memorizes domains. The grouped split removes that.

What phishscope does about it: the `canonical` mode strips the scheme and `www.`, and the `host` mode (the default for `train`) scores the hostname alone, since that is the only part both classes share. Even then, what remains is optimistic: legitimate hosts in PhiUSIIL are popular, mostly bare second-level domains, so a legitimate subdomain such as `hxxps://docs[.]example[.]com` scores 0.51 and is flagged.

## Drift

PhiUSIIL has no per-URL collection dates, so no temporal split was possible; the grouped-by-domain split stands in for "new sites the model has not seen". Phishing URLs drift fast (cheap TLDs rotate, kits move to free hosting and site builders, brand targets follow the news), so expect these numbers to decay. Retrain on fresh labeled URLs, and track the share of URLs scoring above the threshold week to week.

## Usage

```bash
python -m pip install -e ".[dev]"

python scripts/fetch_data.py          # downloads the PhiUSIIL zip, checks sha256, extracts to data/raw/
phishscope train                      # host-only model, saved to models/phishscope.pkl
phishscope eval --out reports         # all splits and modes, leakage audit, reports/report.html
phishscope explain "hxxp://paypal[.]com[.]secure-login[.]example[.]com/webscr"
phishscope explain "https://www.example.org" --json --top 3
```

`explain` accepts defanged input and refangs it in memory; it still only parses the string. Example output:

```text
score 1.000  (likely phishing)
top reasons (log-odds shift vs a typical URL):
  +3.73  length of scored string = 42  (toward phishing)
  +2.94  dots in host = 4  (toward phishing)
  +2.41  host entropy = 3.86  (toward phishing)
  +1.61  host tokens = 6  (toward phishing)
  +1.34  suspicious words (login, verify...) = 2  (toward phishing)
```

Contributions come from single-feature substitution: each feature is swapped for its training median and the change in the boosting model's log-odds is reported. No `shap` dependency. It ignores interactions between correlated features, so read it as "what moved the score".

Without the dataset, `--synthetic N` trains or evaluates on N made-up URLs on reserved names; the tests and CI use only that. Peak memory for a full `eval` on all 235k rows was about 470 MB working set (1.25 GB commit), and it runs in about 1.5 minutes on a 6-core desktop.

## Features

36 lexical features, all pure functions in `src/phishscope/features.py`: lengths of URL, host, path and query; path depth and query parameter count; digit, host-digit and special-character ratios; Shannon entropy of the URL and host; subdomain depth; dots and hyphens in the host; `@`, `%`, `=`/`&` counts; IP host; punycode or non-ASCII host; explicit port; suspicious-word count; TLD class (generic, country, new gTLD, often-abused); brand word in the subdomain, a brand look-alike registered domain, brand word in the path (small hardcoded list of generic brand words); URL shortener; longest token; host token count; `//` in the path; https and `www`. The registered domain comes from a small hardcoded suffix list, with no Public Suffix List download.

## Limits

- Lexical only. It cannot see the page, the certificate, the domain age or reputation.
- Compromised legitimate sites keep a clean old domain; only the path looks odd, and the default host model ignores the path.
- URL shorteners and redirectors hide the destination. The model flags them as a class, which also flags harmless short links.
- Phishing on big shared platforms (cloud storage, form builders, site builders) borrows a trusted registered domain.
- PhiUSIIL's legitimate side is popular homepages only. Real legitimate traffic has deep paths, query strings and subdomains the model has never seen, so false positives in the wild will be higher than measured.
- See [MODEL_CARD.md](MODEL_CARD.md) for intended use and failure modes.

## Data

Prasad, A. and Chandra, S. (2024). *PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning.* Computers & Security, 136, 103545. https://doi.org/10.1016/j.cose.2023.103545

Dataset: PhiUSIIL Phishing URL Dataset, UCI Machine Learning Repository (id 967), https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset, licensed CC BY 4.0. 235,795 rows (134,850 legitimate, 100,945 phishing); 235,370 after removing duplicate URLs. Only the `URL` and `label` columns are used for training; a few other columns are read for the leakage audit. Raw data is downloaded to `data/raw/`, which is gitignored, and is never committed.

## Related projects

- [eml-trace](https://github.com/chasebuilds/eml-trace): offline header and DKIM/SPF/DMARC forensics for the whole message, not just its URLs.
- [dns-zone-lint](https://github.com/chasebuilds/dns-zone-lint): checks your own SPF, DMARC and DKIM records before attackers rely on their gaps.

## License

MIT, see [LICENSE](LICENSE).

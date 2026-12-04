# Model card: phishscope (host-only, v0.1.0)

## Model

- **Type:** scikit-learn `HistGradientBoostingClassifier` (250 iterations, 31 leaves, learning rate 0.08, L2 1.0), followed by a sigmoid (Platt) calibration map fitted on a held-out fold that is grouped by registered domain. A standardized logistic regression on the same features is trained alongside as a baseline.
- **Input:** one URL string. The default `host` mode strips the scheme, a leading `www.`, the path, query and fragment, and computes 24 lexical features of the hostname. `canonical` (34 features) and `raw` (36 features) modes exist for the evaluation.
- **Output:** a probability that the URL is phishing, plus per-feature log-odds contributions (single-feature substitution against training medians).
- **No network access.** The model never resolves, requests or looks up a URL.

## Intended use

- Triage and teaching: a first-pass score on URL strings where nothing else is known, such as a queue of reported links, a log line, or a classroom demo of honest ML evaluation.
- A feature in a larger system that also looks at reputation, page content and user reports.

## Not intended for

- Blocking or allowing traffic on its own.
- Judging whether a specific person or organization is malicious.
- Any setting where a false positive harms someone (account suspension, takedown requests) without human review.

## Training data

PhiUSIIL Phishing URL Dataset (Prasad and Chandra, Computers & Security 2024, UCI id 967, CC BY 4.0). 235,795 rows, 235,370 unique URLs, 42.7% phishing after relabeling to 1 = phishing. Only the `URL` and `label` columns are used for training. The dataset has no per-URL collection dates. Its legitimate side is popular homepages written as `https://www.<domain>` with no path.

## Metrics (test split, seed 0)

| Setup | PR-AUC | ROC-AUC | Precision @1% FPR | Recall @1% FPR | Brier |
|---|---|---|---|---|---|
| raw URL, random split (the misleading number) | 0.999 | 0.998 | 0.989 | 0.996 | 0.0021 |
| host only, random split | 0.888 | 0.869 | 0.979 | 0.627 | 0.1186 |
| **host only, grouped by registered domain** | **0.843** | **0.839** | **0.972** | **0.540** | **0.1335** |
| logistic baseline, host only, grouped | 0.815 | 0.810 | 0.968 | 0.476 | 0.1461 |

Precision at 1% FPR is computed at a 42.7% phishing share. At realistic base rates (well under 1% of traffic) precision at that threshold would be much lower; recall at 1% FPR is the more portable number.

## Leakage found

- PhiUSIIL's legitimate URLs all match `https://www.<domain>` with no path (100%, against 1.0% of phishing URLs). On raw URLs the model learns this shape and scores 0.999. The host mode removes it.
- The dataset column `URLSimilarityIndex` separates the classes with AUC 0.996 on its own, and page-based columns (`LineOfCode`, `NoOfExternalRef`, `NoOfImage`) reach 0.98 to 0.99. They are not used.
- A random split puts 22.9% of test rows on a registered domain already seen in training. The grouped split removes this overlap.

## Limits and failure modes

- **Compromised legitimate sites:** phishing pages on an old, clean domain look legitimate by host. The default model ignores the path, where the only signal would be.
- **URL shorteners and redirectors:** the string hides the destination. Shorteners are flagged as a class, so harmless short links are flagged too.
- **Shared platforms:** phishing on cloud storage, form builders and site builders borrows a trusted registered domain.
- **Legitimate subdomains and long URLs:** PhiUSIIL's legitimate examples are bare homepages, so legitimate hosts with subdomains (for example `hxxps://docs[.]example[.]com`, scored 0.51) lean toward phishing. Expect more false positives in real traffic than measured.
- **IDN and non-Latin domains:** punycode is a phishing signal in this data, which penalizes legitimate internationalized domains.
- **Drift:** no dates, so no temporal test. Phishing infrastructure changes quickly; retrain on fresh labeled data and monitor the share of high scores.
- **Explanations** are single-feature substitutions and ignore interactions between correlated features (for example host length and entropy).

## Ethical and safety notes

- All examples in the docs and report are hand-written on reserved names (`example.com`, `.test`, documentation IP ranges) and shown defanged.
- Model files are pickles: load only models you trained yourself.

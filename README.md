# Indian High Court judgment search

Search English judgment text and return ranked AWS PDF links. This CPU pilot covers Sikkim, 2022–2025. It does not answer questions, determine applicable law or check whether a judgment remains good law. Verify results against official court records.

## Train on Google Colab

Open [Colab](https://colab.research.google.com/), select **Upload notebook**, choose **Train.ipynb**, and select **Runtime → Run all**. Use a fresh CPU runtime. All scripts are embedded. No GitHub token, AWS key, paid GPU or Drive mount is required. Allow the final model.zip download before the runtime expires. Downloads resume at complete archive boundaries within a surviving cache.

## Pilot weights

pilot-weights.json stores the trained ranking coefficients in feature order. Use the dot product for ranking. The full index contains case-level terms and stays out of the public repository. Run the notebook to build a private index.

## Run locally

Use Python 3.11 or 3.12 and Poppler's pdftotext (Ubuntu package poppler-utils). From the project directory, in a virtual environment, run

```sh
python -m pip install -r requirements.txt
# For a downloaded model.zip, skip preparation and training
python -m zipfile -e model.zip model
python search.py --query "anticipatory bail criminal procedure" --method word_cosine
python search.py --query "land acquisition compensation"
python -m unittest -v
```

For fresh training in a clean working directory run

```sh
python prepare.py --years 2022 2023 2024 2025 --court 11_24 --bench sikkimhc_pg
python search.py
python -m unittest -v
```

Use [the archive documentation](https://github.com/vanga/indian-high-court-judgments/blob/main/opendata/docs/dataset.md) for other court and bench identifiers. Select at least three populated years. Default download cap is 500 MB. The benchmark computes all pairs in memory and stops above 3,000 cases. For a national index, shard by bench and year and use a disk-backed search engine. Refresh the cache when upstream files change. Run python notebook.py after editing source files.

## Pilot results

The local CPU run read 586 PDFs, skipped 160 short or duplicate texts and one duplicate case or oversized file, and indexed 425 cases. The filename prefix serves as the case identifier. Processing retains the first usable order encountered per case, newest archive year first. Scanned pages lack OCR. Names, repeated templates, connected matters and English-only filtering can bias scores.

We removed 32 words from the middle of each judgment and used them as a proxy query. All remaining documents contribute vocabulary and document frequencies, including test candidates. Only the 215 training queries from 2022–23 supplied labels. Each positive had 12 hard negatives from BM25. A logistic regression combines TF-IDF cosine, BM25, term coverage and bigram cosine. Validation on 97 cases from 2024 selected C=0.01 by mean reciprocal rank (MRR). The exported search index restores full text features after evaluation.

| Method | 2025 MRR | Source in top five, 113 queries |
|---|---:|---:|
| TF-IDF cosine | 0.625 | 76.1% |
| BM25 | 0.572 | 69.9% |
| Validation-selected logistic model | 0.586 | 74.3% |

The default preserves validation selection. Use --method word_cosine for the strongest observed test baseline. Scores rank results and are uncalibrated. The benchmark measures passage attribution. Real query relevance requires independently judged questions, including no-match queries and multiple valid judgments. Reserve a fresh test set before further tuning.

## GitHub release

Only release the full index to a private repository. Review NOTICE.md before distribution. The model contains sparse term counts, vocabulary and links, which can expose sensitive information. The raw documents, caches and credentials are excluded from Git. Use a clean model directory since the archive includes its contents.

After pushing to a private repository, run these commands from its checkout with GitHub CLI authenticated and Contents write access. Choose a fresh version tag for each release.

```sh
sha256sum model.zip > model.zip.sha256
gh release create v0.1.0 model.zip model.zip.sha256 --target "$(git rev-parse HEAD)" --title "Sikkim search pilot" --notes-file NOTICE.md
```

The pilot archive is about 4.1 MiB. Git LFS is unnecessary. Download both assets and run sha256sum -c model.zip.sha256 before extraction.

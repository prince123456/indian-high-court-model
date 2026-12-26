"""Train or query a compact judgment retrieval model."""
import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

FEATURES = ["word_cosine", "bm25", "coverage", "bigram_cosine"]


def vectorizer(vocabulary=None):
    return CountVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
                           ngram_range=(1, 2), max_features=150000, vocabulary=vocabulary)


def build(texts):
    v = vectorizer()
    counts = v.fit_transform(texts).astype(float)
    df = np.asarray((counts > 0).sum(axis=0)).ravel()
    idf = np.log((len(texts) + 1) / (df + 0.5))
    words = np.array([" " not in term for term in v.get_feature_names_out()])
    unigram = counts.multiply(words).tocsr()
    unigram.eliminate_zeros()
    lengths = np.asarray(unigram.sum(axis=1)).ravel()
    bm = unigram.copy()
    k = 1.5 * (0.25 + 0.75 * lengths / lengths.mean())
    bm.data = 2.5 * bm.data / (bm.data + np.repeat(k, np.diff(bm.indptr)))
    tfidf = counts.log1p().multiply(idf)
    matrices = [normalize(tfidf.multiply(words)), bm.multiply(idf).tocsr(),
                unigram.sign(), normalize(tfidf.multiply(~words))]
    return v, idf, words, matrices


def features(index, queries):
    v, idf, words, matrices = index
    counts = v.transform(queries).astype(float)
    w = counts.sign().multiply(words)
    tfidf = counts.log1p().multiply(idf)
    inputs = [normalize(tfidf.multiply(words)), w, normalize(w, norm="l1"),
              normalize(tfidf.multiply(~words))]
    return np.stack([(x @ m.T).toarray() for x, m in zip(inputs, matrices)], axis=-1)


def split_passage(row):
    tokens = row["body"].split()
    middle = len(tokens) // 2
    return (" ".join(tokens[:middle] + tokens[middle + 32:]),
            " ".join(tokens[middle:middle + 32]))


def evaluate(x, targets, weights):
    scores = x @ weights
    correct = scores[np.arange(len(targets)), targets]
    # Treat tied candidates conservatively.
    ranks = (scores >= correct[:, None]).sum(axis=1)
    return dict(mrr=float(np.mean(1 / ranks)), hit_at_5=float(np.mean(ranks <= 5)))


def train(cache, out):
    rows = json.loads((cache / "cases.json").read_text())
    years = sorted({r["year"] for r in rows})
    if len(years) < 3:
        raise ValueError("Need at least three years with usable cases")
    docs, queries = zip(*(split_passage(r) for r in rows))
    train_ids, valid, test = [np.array([i for i, r in enumerate(rows) if r["year"] in group])
                              for group in (years[:-2], years[-2:-1], years[-1:])]
    if min(map(len, (train_ids, valid, test))) < 10:
        raise ValueError("Need at least ten distinct cases per split")
    if len(rows) > 3000:
        raise ValueError("This in-memory benchmark supports up to 3000 cases. Choose smaller archives.")
    # All candidate documents are searchable, but no withheld passage is indexed.
    x = features(build(docs), queries)
    pairs, labels = [], []
    for i in train_ids:
        hard = [j for j in np.argsort(-x[i, :, 1]) if j != i][:12]
        pairs.extend(x[i, [i] + hard])
        labels.extend([1] + [0] * len(hard))
    scale = np.maximum(np.std(pairs, axis=0), 1e-6)
    choices = dict(zip(FEATURES[:2], np.eye(4)[:2]))
    for c in (0.01, 0.1, 1, 10):
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=500)
        clf.fit(np.asarray(pairs) / scale, labels)
        choices[f"logistic_C{c}"] = clf.coef_[0] / scale
    validation = {k: evaluate(x[valid], valid, w) for k, w in choices.items()}
    selected = max(validation, key=lambda k: validation[k]["mrr"])
    report = dict(cases=len(rows), train=len(train_ids), validation_year=years[-2],
                  validation_cases=len(valid), test_year=years[-1], test_cases=len(test),
                  validation=validation, selected=selected,
                  test={k: evaluate(x[test], test, choices[k])
                        for k in dict.fromkeys(["word_cosine", "bm25", selected])})
    print(json.dumps(report, indent=2))
    del x
    v, idf, words, matrices = build([r["body"] for r in rows])
    out.mkdir(parents=True, exist_ok=True)
    for name, matrix in zip(FEATURES, matrices):
        sparse.save_npz(out / f"{name}.npz", matrix.astype("float32"))
    np.savez_compressed(out / "terms.npz", idf=idf, words=words)
    data = dict(terms=v.get_feature_names_out().tolist(),
                documents=[r["url"] for r in rows], selected=selected,
                weights={k: w.tolist() for k, w in choices.items()})
    (out / "index.json").write_text(json.dumps(data))
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    shutil.copy(cache / "sources.json", out)
    shutil.copy("NOTICE.md", out)
    shutil.make_archive(str(out), "zip", out)


def search(out, query, method=None):
    data = json.loads((out / "index.json").read_text())
    matrices = [sparse.load_npz(out / f"{name}.npz") for name in FEATURES]
    with np.load(out / "terms.npz") as terms:
        index = vectorizer(data["terms"]), terms["idf"], terms["words"], matrices
        x = features(index, [query])[0]
    scores = x @ data["weights"][method or data["selected"]]
    return [(float(scores[i]), data["documents"][i])
            for i in np.argsort(-scores) if scores[i] > 0 and x[i, 2] > 0][:5]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--out", type=Path, default=Path("model"))
    parser.add_argument("--query")
    parser.add_argument("--method", choices=["word_cosine", "bm25"])
    args = parser.parse_args()
    if args.query is None:
        train(args.cache, args.out)
    else:
        hits = search(args.out, args.query, args.method)
        for score, url in hits:
            print(f"{score:.3f}", url)
        if not hits:
            print("No matching indexed terms.")

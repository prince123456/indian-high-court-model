import json
import unittest
from pathlib import Path

import numpy as np

from search import build, evaluate, features, search, split_passage


class Tests(unittest.TestCase):
    def test_passage_removed(self):
        doc, query = split_passage({"body": " ".join(map(str, range(200)))})
        self.assertFalse(set(doc.split()) & set(query.split()))
        self.assertEqual(len(query.split()), 32)

    def test_matching(self):
        x = features(build(["criminal bail", "land acquisition"]), ["bail"])
        self.assertGreater(x[0, 0, 0], x[0, 1, 0])
        self.assertEqual(evaluate(x, np.array([0]), np.ones(4))["mrr"], 1)

    def test_notebook(self):
        for cell in json.loads(Path("Train.ipynb").read_text())["cells"]:
            source = "".join(cell["source"])
            if source.startswith("%%writefile"):
                header, body = source.split("\n", 1)
                self.assertEqual(Path(header.split()[1]).read_text(), body)
            elif cell["cell_type"] == "code":
                compile(source, "<cell>", "exec")

    @unittest.skipUnless(Path("model/index.json").exists(), "train first")
    def test_export(self):
        self.assertEqual(search(Path("model"), "1234"), [])
        for method in (None, "word_cosine", "bm25"):
            hits = search(Path("model"), "anticipatory bail", method)
            self.assertTrue(hits and hits[0][1].endswith(".pdf"))

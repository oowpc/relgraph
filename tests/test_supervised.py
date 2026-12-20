import json
import random
import tempfile
import unittest
from pathlib import Path

from relgraph.cli import main
from relgraph.matcher import Matcher
from relgraph.supervised import Classifier, candidates, train, _Trainer


class SpanTest(unittest.TestCase):
    def test_trie_matches_exhaustive_search(self):
        rng = random.Random(100)
        for _ in range(100):
            text = "".join(rng.choices("abcd", k=24))
            words = {text[i:i + rng.randint(1, 6)] for i in range(len(text))}
            m = Matcher(words)
            all_hits = [(i, i + len(w), w) for i in range(len(text))
                        for w in words if text.startswith(w, i)]
            maximal = [s for s in all_hits if not any(
                other != s and other[0] <= s[0] and other[1] >= s[1] for other in all_hits)]
            self.assertEqual(m.find(text), {s[2] for s in all_hits})
            self.assertEqual(m.find_spans(text), sorted(maximal))

    def test_candidates(self):
        m = Matcher(["甲城", "乙城", "丙城", "甲城乙"])
        pairs = {(a[2], b[2]) for a, b, _ in candidates("甲城乙城，丙城。甲城", m)}
        self.assertIn(("甲城乙", "丙城"), pairs)
        self.assertIn(("乙城", "甲城"), pairs)
        self.assertNotIn(("甲城乙", "乙城"), pairs)
        self.assertNotIn(("甲城", "甲城"), pairs)


class ClassifierTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.train = self.root / "train.jsonl"
        self.matcher = Matcher(["甲城", "乙城", "丙城", "丁城"])
        rows = []
        for a, b in [("甲城", "乙城"), ("丙城", "丁城")]:
            spo = [{"subject": a, "object": {"@value": b}, "predicate": r}
                   for r in ("管理", "管辖")]
            rows.extend([{"text": a + "管理" + b, "spo_list": spo},
                         {"text": b + "隶属" + a, "spo_list": spo},
                         {"text": a + "邻近" + b, "spo_list": []}])
        self.train.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def test_average(self):
        learner = _Trainer([("r", False)])
        # 单特征，四次更新后的权重依次为 1、1、0、0。
        for truth in (True, True, False, False):
            learner.update(["f"], "a", "b", {("a", "r", "b")} if truth else set())
        self.assertEqual(learner.finish()["weights"]["f"], [(0, 0.5)])

    def test_prediction(self):
        clf = Classifier(train(self.train, epochs=5))
        expected = {("甲城", r, "丁城") for r in ("管理", "管辖")}
        for text in ["甲城管理丁城", "丁城隶属甲城"]:
            self.assertEqual(set(clf.predict(text, self.matcher)), expected)
        self.assertFalse(clf.predict("甲城邻近丁城", self.matcher))
        self.assertFalse(clf.predict("甲城管理未知", self.matcher))

    def test_cli(self):
        self.root.joinpath("words").write_text("甲城 2\n丁城 2\n", encoding="utf-8")
        self.root.joinpath("input").write_text("丁城隶属甲城\n丁城隶属甲城", encoding="utf-8")
        path = self.root / "model.json"
        path.write_text(json.dumps(train(self.train, epochs=5)), encoding="utf-8")
        out = self.root / "out"
        main(["--concepts", str(self.root / "words"), "--corpus", str(self.root / "input"),
              "--model", str(path), "--out", str(out)])
        edges = json.loads((out / "classified.json").read_text(encoding="utf-8"))
        self.assertEqual(edges, json.loads((out / "edges.json").read_text(encoding="utf-8"))["typed"])
        self.assertEqual(len(edges), 2)
        self.assertEqual(edges[0]["cooc"], 2)
        self.assertEqual(edges[0]["evidence"], ["丁城隶属甲城"])


class SupervisedIntegrationTest(unittest.TestCase):
    def test_embedded_vocab(self):
        from relgraph.supervised import main as train_cli
        root = Path(__file__).resolve().parents[1] / "examples" / "relations"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            path = out / "model.json"
            train_cli([str(root / "train.jsonl"), "--out", str(path), "--epochs", "5"])
            main(["--model", str(path), "--corpus", str(root / "corpus.txt"), "--out", tmp])
            edge, = json.loads((out / "classified.json").read_text(encoding="utf-8"))
            self.assertEqual((edge["source"], edge["relation"], edge["target"]),
                             ("甲城", "管辖", "丁区"))

    def test_invalid_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            path.write_text('{"text":"abc","spo_list":[{}]}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "train.jsonl:1"):
                train(path)

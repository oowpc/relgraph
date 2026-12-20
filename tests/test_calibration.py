import json
import tempfile
import unittest
from pathlib import Path

from relgraph.calibration import (collect, cutoff, fit, logistic, probability,
                                  samples, sigmoid, split, vector)
from relgraph.matcher import Matcher
from relgraph.supervised import Classifier, FORMAT, main


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.base = self.root / "base"
        self.held = self.root / "held"
        self.data = dict(format=FORMAT, types={"甲城": "", "乙城": "", "丙城": ""},
                         models=[["", "", dict(labels=[["管理", False], ["管理", True]],
                                                weights={"bias": [[0, -2], [1, -1]]})]])
        self.matcher = Matcher(self.data["types"])

    def test_expansion_pooling_and_rejection(self):
        key = ("乙城", "管理", "甲城")
        text = "甲城辖乙城，甲城辖乙城"
        clf = Classifier(self.data)
        self.assertFalse(clf.predict(text, self.matcher))
        bags = collect(clf, [text, text], self.matcher, cap=1)
        self.assertEqual(bags[key].mentions, 6)
        self.assertEqual(bags[key].documents, 2)
        self.assertIn("mentions=3", vector(key, bags[key], 3))
        self.assertNotIn("mentions=3", vector(key, bags[key], 2))
        model = dict(stage=3, weights={"bias": 0.}, threshold=.5)
        self.data["calibration"] = model
        clf = Classifier(self.data)
        edge, = clf.extract(["甲城辖乙城"] * 2, self.matcher)
        self.assertEqual((edge["source"], edge["relation"], edge["target"]), key)
        self.assertEqual(edge["probability"], .5)
        self.assertEqual(edge["margin"], -1)
        self.assertEqual(edge["cooc"], 2)
        self.assertEqual(edge["evidence"], ["甲城辖乙城"])
        model["expand"] = False
        self.assertFalse(clf.extract([text], self.matcher))
        model["expand"] = True
        model["threshold"] = .6
        self.assertFalse(clf.extract([text], self.matcher))

    def test_never_updated_label_is_not_a_candidate(self):
        self.data["models"][0][2]["labels"].append(["未对齐", False])
        clf = Classifier(self.data)
        self.assertEqual(set(collect(clf, ["甲城辖乙城"], self.matcher)),
                         {("乙城", "管理", "甲城")})

    def test_logistic_and_cutoff(self):
        counts = {("a",): (4, 4), ("b",): (1, 6)}
        w = logistic(counts)
        self.assertGreater(probability(w, ("a",)), probability(w, ("b",)))
        self.assertEqual(sigmoid(-10000), 0)
        self.assertEqual(sigmoid(10000), 1)
        self.assertAlmostEqual(4 * probability(w, ("a",)) + 6 * probability(w, ("b",)), 5, places=4)
        self.assertEqual(cutoff(counts, w, 5, 1), probability(w, ("a",)))
        self.assertEqual(cutoff(counts, w, 100, 1), probability(w, ("b",)))
        self.assertEqual(cutoff(counts, w, 100, .1), probability(w, ("a",)))
        with self.assertRaises(ValueError):
            fit({}, set(), beta=float("nan"))
        with self.assertRaises(ValueError):
            logistic({("a",): (0, 1)})

    def test_ties_and_invalid_input(self):
        counts = {("a",): (1, 1), ("b",): (0, 10), ("c",): (1, 1)}
        w = {"bias": 0, "a": 1, "b": 1}
        self.assertEqual(cutoff(counts, w, 2, 1), .5)
        bad = self.root / "invalid"
        bad.write_text('{}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid:1"):
            split(bad, self.base, self.held)

    def test_exclude_known(self):
        line = json.dumps(dict(text="甲城辖乙城", spo_list=[
            dict(subject="乙城", predicate="管理", object="甲城")])) + "\n"
        self.base.write_text(line, encoding="utf-8")
        self.held.write_text(line, encoding="utf-8")
        bags, gold = samples(self.base, self.held, Classifier(self.data))
        self.assertFalse(bags)
        self.assertFalse(gold)

    def test_split_train_and_reload(self):
        path = self.root / "train"
        rows = []
        for i in range(200):
            a, b = ("甲城", "乙城") if i % 2 else ("丙城", "丁城")
            rows.append(dict(text=f"{i}{a}管理{b}",
                             spo_list=[dict(subject=a, predicate="管理", object=b)]))
        for i in range(100):
            rows.append(dict(text=f"{i}甲城管理丁城", spo_list=[]))
        path.write_text("".join(json.dumps(r) + "\n" for r in rows * 2), encoding="utf-8")
        split(path, self.base, self.held)
        lines = lambda p: set(p.read_text(encoding="utf-8").splitlines())
        self.assertFalse(lines(self.base) & lines(self.held))
        held = lines(self.held)
        # 只在留出集标注一个新事实，另保留不同实体对的负例。
        for row in rows:
            if json.dumps(row) in held and row["text"].endswith("甲城管理丁城"):
                row["spo_list"] = [dict(subject="甲城", predicate="管理", object="丁城")]
                break
        rows.extend(dict(text=f"{i}丙城管理乙城", spo_list=[]) for i in range(100))
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        out = self.root / "model"
        main([str(path), "--calibrate", "--beta", ".5", "--out", str(out)])
        classifier = Classifier.load(out)
        self.assertEqual(classifier.calibration["beta"], .5)
        self.assertFalse(classifier.calibration["expand"])
        self.assertEqual(len(classifier.types), 4)
        main([str(path), "--calibrate", "--expand-candidates",
              "--calibration-features", "context", "--out", str(out)])
        classifier = Classifier.load(out)
        self.assertTrue(classifier.calibration["expand"])
        self.assertEqual(classifier.calibration["stage"], 2)
        main([str(path), "--calibrate", "--nested", "--context-vectors",
              "--resolve-types", "--out", str(out)])
        classifier = Classifier.load(out)
        self.assertTrue(classifier.semantics.nested)
        self.assertIsNotNone(classifier.semantics.vectors)
        self.assertFalse(classifier.calibration["expand"])

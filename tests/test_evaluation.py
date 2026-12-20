import json
import tempfile
import unittest
from pathlib import Path

from relgraph.bootstrap import bootstrap
from relgraph.cli import main
from relgraph.concepts import load_concepts
from relgraph.evaluation import evaluate, load_triples
from relgraph.matcher import Matcher
from relgraph.textutil import split_sentences

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class ScoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = EXAMPLES / "authors"
        cls.matcher = Matcher(load_concepts(root / "dict.txt"))
        cls.seeds = load_triples(root / "seeds.tsv")
        cls.sents = split_sentences((root / "corpus.txt").read_text(encoding="utf-8"))

    def test_feedback(self):
        edges, report = bootstrap(self.sents, self.matcher, self.seeds)
        scores = [{p["gap"]: p["score"] for p in row} for row in report["rounds"]]
        self.assertAlmostEqual(edges[0]["score"], (2/6 + 2/4) / 2)
        self.assertEqual(scores[0]["创作了"], scores[1]["创作了"])
        self.assertAlmostEqual(scores[1]["出自"], 2 * edges[0]["score"] / 3)
        self.assertLess(edges[-1]["score"], edges[0]["score"])

    def test_threshold_and_stop(self):
        edges, report = bootstrap(self.sents, self.matcher, self.seeds, min_score=0.4)
        self.assertEqual(len(edges), 2)
        pending = {e["source"]: e["reason"] for e in report["pending"]}
        self.assertEqual(pending["钱钟书"], "关系得分低于阈值")
        self.assertEqual(len(report["rounds"]), 2)
        with self.assertRaises(ValueError):
            bootstrap(self.sents, self.matcher, self.seeds, min_score=float("nan"))


class EvaluationTest(unittest.TestCase):
    def test_exact_match_and_exclusion(self):
        def edge(a, r, b):
            return dict(source=a, relation=r, target=b)
        seeds = {("甲", "发放", "补贴")}
        gold = seeds | {("乙", "发放", "补贴"), ("丙", "受理", "申请")}
        hits = [edge("甲", "发放", "补贴"), edge("乙", "发放", "补贴")] * 2
        result = evaluate(hits + [edge("申请", "受理", "丙")], gold, seeds)
        self.assertEqual(result["micro"]["f1"], 0.5)
        self.assertEqual(result["by_relation"]["发放"]["tp"], 1)
        self.assertEqual(result["false_positives"], [("申请", "受理", "丙")])
        self.assertEqual(result["false_negatives"], [("丙", "受理", "申请")])
        self.assertEqual(evaluate([], gold)["micro"]["precision"], 0)
        with self.assertRaises(ValueError):
            evaluate([], seeds, seeds)

    def test_benefits_cli(self):
        root = EXAMPLES / "benefits"
        with tempfile.TemporaryDirectory() as out:
            args = ["--concepts", str(root / "dict.txt"), "--corpus", str(root / "corpus.txt"),
                    "--seeds", str(root / "seeds.tsv"), "--out", out]
            main(args)
            report = json.loads((Path(out) / "bootstrap.json").read_text(encoding="utf-8"))
            patterns = {e["source"]: e["patterns"] for e in report["learned"]}
            self.assertIn("由…发放", patterns["丙区"])
            self.assertEqual(report["pending"][0]["patterns"], ["负责发放"])
            before = (Path(out) / "edges.json").read_bytes()
            main(args + ["--gold", str(root / "gold.tsv")])
            self.assertEqual(before, (Path(out) / "edges.json").read_bytes())
            result = json.loads((Path(out) / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(result["micro"]["tp"], 2)
            self.assertEqual(result["false_positives"], [])
            self.assertEqual(result["false_negatives"], [["丁区", "发放", "住房补助"]])

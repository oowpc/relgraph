import json
import tempfile
import unittest
from pathlib import Path

from relgraph.bootstrap import bootstrap, load_seeds
from relgraph.cli import main
from relgraph.concepts import load_concepts
from relgraph.cooccur import count_cooccurrence, score_edges
from relgraph.hearst import extract_all
from relgraph.matcher import Matcher
from relgraph.textutil import split_sentences

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "authors"


class LearningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        concepts = load_concepts(EXAMPLE / "dict.txt")
        cls.matcher = Matcher(concepts)
        cls.seeds = load_seeds(EXAMPLE / "seeds.tsv", concepts)
        cls.sentences = split_sentences((EXAMPLE / "corpus.txt").read_text(encoding="utf-8"))

    def test_iterations(self):
        edges, report = bootstrap(self.sentences, self.matcher, self.seeds)
        self.assertEqual({(e["source"], e["target"], e["round"]) for e in edges}, {
            ("老舍", "骆驼祥子", 1), ("莫言", "红高粱", 1), ("钱钟书", "围城", 2)})
        self.assertEqual([e["source"] for e in report["pending"]], ["巴金"])
        self.assertEqual(len(report["rounds"]), 3)
        self.assertEqual(len(bootstrap(self.sentences, self.matcher, self.seeds, 1)[0]), 2)

    def test_no_repetition_or_negation_as_support(self):
        extra = ["巴金创作了寒夜。"] * 12 + ["寒夜的作者是巴金？", "据说寒夜的作者是巴金。"]
        edges, report = bootstrap(self.sentences + extra, self.matcher, self.seeds)
        self.assertEqual(len(edges), 3)
        edge, = report["pending"]
        self.assertEqual(edge["cooc"], 13)
        self.assertEqual(edge["evidence"], ["巴金创作了寒夜。"])

    def test_two_patterns_in_one_sentence_stay_pending(self):
        sents = self.sentences[:-1] + ["巴金创作了寒夜，寒夜的作者是巴金。"] * 3
        _, report = bootstrap(sents, self.matcher, self.seeds)
        edge, = report["pending"]
        self.assertEqual(len(edge["patterns"]), 2)
        self.assertEqual(len(edge["evidence"]), 1)

    def test_conflicting_direction(self):
        extra = ["呐喊创作了鲁迅。"]
        edges, report = bootstrap(self.sentences + extra, self.matcher, self.seeds)
        self.assertFalse(edges)
        self.assertEqual([p["gap"] for p in report["rounds"][0]], ["的作者是"])

    def test_duplicate_seed_pair_cannot_teach_pattern(self):
        edges, report = bootstrap(["鲁迅创作了呐喊。"] * 10, self.matcher, self.seeds)
        self.assertEqual(report["rounds"], [[]])
        self.assertFalse(edges)

    def test_invalid_seed(self):
        with self.assertRaisesRegex(ValueError, "词典"):
            load_seeds(EXAMPLE / "seeds.tsv", {"鲁迅"})

    def test_cli(self):
        with tempfile.TemporaryDirectory() as out:
            main(["--concepts", str(EXAMPLE / "dict.txt"), "--corpus", str(EXAMPLE / "corpus.txt"),
                  "--seeds", str(EXAMPLE / "seeds.tsv"), "--out", out, "--min-npmi", "0.5"])
            report = json.loads((Path(out) / "bootstrap.json").read_text(encoding="utf-8"))
            typed = json.loads((Path(out) / "edges.json").read_text(encoding="utf-8"))["typed"]
            self.assertEqual(len(typed), 3)
            self.assertEqual(typed, report["learned"])
            self.assertIn("钱钟书", (Path(out) / "graph.html").read_text(encoding="utf-8"))


class StatisticsTest(unittest.TestCase):
    def test_npmi(self):
        pair = ("甲方", "乙方")
        df = {"甲方": 10, "乙方": 10}
        def score(n, c, threshold=None):
            return score_edges({pair: c}, df, n, 1, 0, threshold)[0]
        self.assertEqual(score(10, 10)[0]["npmi"], 0)
        self.assertEqual(score(20, 10)[0]["npmi"], 1)
        self.assertEqual(score(100, 5)[0]["npmi"], 0.5372)
        self.assertFalse(score(100, 5, 0.54))

    def test_nested_subject_counted_once_per_sentence(self):
        matcher = Matcher(["社会救助", "救助", "临时救助"])
        sents = ["社会救助包括临时救助。"] * 5
        edge, = extract_all(sents, matcher)
        self.assertEqual(edge["cooc"], 5)
        self.assertEqual(len(edge["evidence"]), 1)
        _, _, evidence, _ = count_cooccurrence(sents, matcher)
        self.assertTrue(all(len(rows) == 1 for rows in evidence.values()))

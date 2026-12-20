import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.semantics import collect as variants
from relgraph.calibration import collect, vector
from relgraph.matcher import Matcher
from relgraph.semantics import Resolver, learn, positions
from relgraph.supervised import Classifier, FORMAT


class SemanticTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "train"
        rows = []
        for text, t, r in [("去甲城看乙城", "城市", "访问"),
                           ("去甲城看乙城", "城市", "访问"),
                           ("由甲城演乙城", "艺人", "出演")]:
            rows.append(dict(text=text, spo_list=[dict(
                subject="甲城", subject_type=t, predicate=r,
                object="乙城", object_type="作品")]))
        self.path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
        self.types = {"甲城": "城市", "乙城": "作品", "甲城乙": "城市", "城乙": "作品"}
        self.matcher = Matcher(self.types)
        self.data = learn(self.path, self.types)
        self.resolver = Resolver(self.data, self.types)

    def classifier(self, semantics):
        models = []
        for t, r in [("城市", "访问"), ("艺人", "出演")]:
            models.append([t, "作品", {"labels": [[r, False]], "weights": {"bias": [[0, 1]]}}])
        return Classifier(dict(format=FORMAT, types=self.types, models=models, semantics=semantics))

    def test_posterior_overrides_prior(self):
        span = (1, 3, "甲城")
        name, p = self.resolver.resolve("由甲城演乙城", span)
        self.assertEqual(name, "艺人")
        self.assertTrue(.5 < p < 1)
        self.assertEqual(self.resolver.resolve("去甲城看乙城", span)[0], "城市")
        self.assertEqual(self.resolver.resolve("未知", (0, 2, "未知")), ("", 1.))

    def test_unaligned_type_is_smoothed(self):
        with self.path.open("a", encoding="utf8") as f:
            f.write(json.dumps({"text": "省略主语", "spo_list": [{
                "subject": "甲城", "subject_type": "未对齐类型",
                "predicate": "访问", "object": "乙城"}]}) + "\n")
        resolver = Resolver(learn(self.path, self.types), self.types)
        self.assertIn("未对齐类型", resolver.contexts)
        self.assertGreater(resolver.resolve("去甲城看乙城", (1, 3, "甲城"))[1], 0.)

    def test_similarity_direction(self):
        pair = ("由甲城演乙城", (1, 3, "甲城"), (4, 6, "乙城"))
        score = self.resolver.similarity
        self.assertGreater(score(*pair, "出演", False), score(*pair, "访问", False))
        self.assertEqual(score(*pair, "出演", True), 0)

    def test_overlap_and_nesting(self):
        self.assertEqual(list(positions("aaa", "aa")), [(0, 2, "aa"), (1, 3, "aa")])
        text = "甲城乙城"
        self.assertEqual(len(self.matcher.find_spans(text, nested=True)), 4)
        clf = self.classifier(self.data)
        rows = list(clf.proposals(text, self.matcher))
        self.assertTrue(any("overlap" in row and row[2] == 0 for row in rows))
        self.assertTrue(any("nested" in row for row in rows))
        self.assertFalse(self.classifier(None).predict(text, self.matcher))

    def test_ablation_matches_production(self):
        texts = ["去甲城看乙城", "由甲城演乙城", "甲城乙城"]
        groups = variants(self.classifier(None), self.resolver, texts, set())
        for name, keys in [("baseline", ()), ("types", ("priors", "contexts", "vocabulary")),
                           ("nested", ()), ("semantic", ("vectors",)), ("combined", tuple(self.data))]:
            options = {k: self.data[k] for k in keys}
            options["nested"] = name in ("nested", "combined")
            bags = collect(self.classifier(options if name != "baseline" else None),
                           texts, self.matcher, expand=False)
            def features(group):
                return {key: vector(key, bag, 3) for key, bag in group.items()}
            self.assertEqual(features(bags), features(groups[name]), name)

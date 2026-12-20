import json
import math
import tempfile
import unittest
from itertools import combinations
from pathlib import Path

from relgraph.analysis import analyze, main
from relgraph.graph import louvain, pagerank, participation, project, shortest_path, suggest


def edges(pairs):
    return [dict(source=a, target=b) for a, b in pairs]


class GraphTest(unittest.TestCase):
    def test_projection(self):
        data = {"typed": edges(["ab", "ba", "ab"]), "cooccur": edges(["bc"]),
                "contain": edges(["cd"])}
        report = analyze(data, path=("a", "c"), limit=1)
        self.assertEqual(report["edge_count"], 2)
        self.assertEqual(report["node_count"], 3)
        self.assertEqual(report["path"]["nodes"], list("abc"))
        self.assertEqual(report["suggestions"][0]["common_neighbors"], ["b"])
        self.assertEqual(analyze(data, ["contain"])["node_count"], 2)

    def test_empty_and_isolated(self):
        self.assertEqual(analyze({"typed": [], "cooccur": []})["nodes"], [])
        adj = project(edges(["aa", "bb"]))
        self.assertEqual(pagerank(adj), {"a": .5, "b": .5})
        labels, q = louvain(adj)
        self.assertEqual(q, 0)
        self.assertEqual(participation(adj, labels), {"a": 0, "b": 0})
        self.assertIsNone(shortest_path(adj, "a", "b"))
        self.assertEqual(shortest_path(adj, "a", "a"), ["a"])
        with self.assertRaises(ValueError):
            shortest_path(adj, "a", "z")

    def test_star(self):
        adj = project(edges(["ab", "ac", "ad"]))
        rank = pagerank(adj)
        self.assertAlmostEqual(sum(rank.values()), 1)
        self.assertAlmostEqual(rank["a"], ((1 - .85) / 4 + .85) / 1.85)
        self.assertEqual(rank["b"], rank["c"])
        with self.assertRaises(RuntimeError):
            pagerank(adj, max_iter=1)
        pairs = suggest(adj, 2)
        self.assertEqual([p["target"] for p in pairs], ["c", "d"])
        self.assertAlmostEqual(pairs[0]["adamic_adar"], 1 / math.log(3))
        self.assertEqual(pairs[0]["jaccard"], 1)

    def test_communities(self):
        pairs = list(combinations("abcd", 2)) + list(combinations("efgh", 2)) + ["de"]
        adj = project(edges(pairs))
        labels, q = louvain(adj)
        self.assertEqual(len(set(labels.values())), 2)
        self.assertNotEqual(labels["d"], labels["e"])
        self.assertAlmostEqual(q, 12/13 - 0.5)
        bridge = participation(adj, labels)
        self.assertEqual(bridge["d"], 3/8)
        self.assertEqual(bridge["a"], 0)
        self.assertEqual(shortest_path(adj, "a", "g"), list("adeg"))

    def test_multilevel_ring_of_cliques(self):
        # 模块度的分辨率限制：大环上的相邻小团合并后仍有正增益。
        n = 30
        pairs = []
        for i in range(n):
            pairs.extend(combinations([f"{i}-{j}" for j in range(3)], 2))
            pairs.append((f"{i}-2", f"{(i+1) % n}-0"))
        labels, q = louvain(project(edges(pairs)))
        self.assertLess(len(set(labels.values())), n)
        self.assertGreater(q, 3/4 - 1/n)

    def test_order_independence(self):
        pairs = ["ab", "ac", "bd", "cd", "de", "ef"]
        def run(pairs):
            return analyze({"typed": edges(pairs)}, ["typed"], ("a", "d"), 3, "jaccard")
        report = run(pairs)
        self.assertEqual(report["path"]["nodes"], list("abd"))
        self.assertEqual(report, run(reversed(pairs)))
        self.assertEqual(report["suggestions"][0]["jaccard"], 1)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as root:
            src = Path(root) / "edges.json"
            dest = Path(root) / "analysis.json"
            raw = json.dumps({"typed": edges(["甲乙", "乙丙"])})
            src.write_text(raw, encoding="utf-8")
            main([str(src), "--layers", "typed", "--suggest", "1", "--out", str(dest)])
            self.assertEqual(src.read_text(encoding="utf-8"), raw)
            report = json.loads(dest.read_text(encoding="utf-8"))
            self.assertEqual(report["suggestions"][0]["common_neighbors"], ["乙"])

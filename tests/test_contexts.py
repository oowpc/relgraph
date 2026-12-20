import tempfile
import unittest
from pathlib import Path

from relgraph.bootstrap import bootstrap, calibrate
from relgraph.hearst import extract_all
from relgraph.matcher import Matcher
from relgraph.patterns import extract_trigger_edges, load_triggers, mine_triggers


class ContextTest(unittest.TestCase):
    def test_trigger_round_trip(self):
        m = Matcher(["甲方", "乙方"])
        terms = ["向", "正在与其合作伙伴共同开发", "is represented by", "基于3D技术开发"]
        sents = [f"甲方 {t} 乙方。" for t in terms]
        rows = mine_triggers(sents, m)
        self.assertEqual({r[0] for r in rows}, set(terms))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "terms.tsv"
            path.write_text("".join(f"{g}\t{n}\t{c}\n" for g,n,c,_ in rows), encoding="utf-8")
            edges = extract_trigger_edges(sents, m, load_triggers(path))
        self.assertEqual({e["relation"] for e in edges}, set(terms))

    def test_no_cross_clause_or_question(self):
        m = Matcher(["甲方", "乙方"])
        rows = mine_triggers(["甲方表示，支持乙方。", "甲方帮助乙方？"], m)
        self.assertEqual(rows, [])

    def test_context_instead_of_sentence_blacklist(self):
        pairs = [("杭州", "甲校"), ("苏州", "乙校"), ("无锡", "丙校")]
        seeds = {(a, "建设", b) for a, b in pairs[:2]}
        matcher = Matcher({x for pair in pairs for x in pair} | {"南京", "丁校"})
        texts = [s for a, b in pairs for s in
                 (f"尚未结束，{a}负责组织实施建设并管理{b}。",
                  f"{b}交给{a}建设。")]
        texts.extend(["南京负责组织实施建设并管理丁校。", "丁校交给南京审核。",
                      "据说丁校交给南京建设。", "丁校交给南京建设吗？"])
        edges, report = bootstrap(texts, matcher, seeds)
        self.assertEqual([(e["source"], e["target"]) for e in edges], [("无锡", "丙校")])
        self.assertEqual(report["pending"][0]["source"], "南京")
        self.assertEqual(report["pending"][0]["cooc"], 1)

    def test_low_coverage_and_calibration(self):
        pairs = [(f"城市{i}", f"机构{i}") for i in range(12)]
        m = Matcher({x for pair in pairs for x in pair})
        seeds = {(a, "设立", b) for a, b in pairs[:2]}
        sents = [f"{a}设立了{b}。" for a,b in pairs]
        sents += [f"{b}位于{a}。" for a,b in pairs[:3]]
        sents += [f"{b}归属{a}。" for a,b in pairs if a != "城市2"]
        unfiltered, _ = bootstrap(sents, m, seeds)
        self.assertEqual(len(unfiltered), 10)
        gold = {("城市2", "设立", "机构2")}
        edges, report = calibrate(sents, m, seeds, gold)
        self.assertEqual([e["source"] for e in edges], ["城市2"])
        self.assertGreater(report["min_score"], 0)
        self.assertEqual(bootstrap(sents, m, seeds, min_score=report["min_score"])[0], edges)

    def test_hearst_boundaries(self):
        long_name = "城乡居民基本医疗保险制度"
        alias = "城乡居民医疗制度管理委员会"
        m = Matcher([long_name, "社会保障", "安全与健康", "供养方式", "集中供养", "分散供养"])
        edges = extract_all([f"{long_name}、安全与健康等社会保障。",
                             f"社会保障包括{long_name}和安全与健康。",
                             f"社会保障（以下简称{alias}）。",
                             "供养方式分为以下集中供养和分散供养两种。"], m)
        self.assertEqual({e["target"] for e in edges if e["relation"] == "包括"},
                         {long_name, "安全与健康"})
        self.assertEqual({e["source"] for e in edges if e["relation"] == "上位"},
                         {long_name, "安全与健康"})
        self.assertEqual({e["target"] for e in edges if e["relation"] == "别名"}, {alias})
        self.assertEqual({e["target"] for e in edges if e["relation"] == "分为"},
                         {"集中供养", "分散供养"})

# -*- coding: utf-8 -*-
"""冒烟测试: 合成语料验证定位/共现/Hearst 三链路。

运行: python -m unittest discover -s tests
"""
import unittest

from relgraph.cooccur import count_cooccurrence, score_edges
from relgraph.hearst import extract_all
from relgraph.matcher import Matcher
from relgraph.textutil import split_sentences

CORPUS = ("特困人员救助供养分为集中供养和分散供养。" * 20
          + "特困人员申请救助供养。" * 15
          + "特困人员、低保对象等困难群众纳入监测范围。" * 12)
CONCEPTS = {"特困人员": 47, "特困人员救助供养": 20, "救助供养": 35, "集中供养": 20,
            "分散供养": 20, "申请": 15, "低保对象": 12, "困难群众": 12, "监测": 12,
            "照料护理标准": 5, "小明": 3}


class SmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher = Matcher(CONCEPTS)
        cls.sents = split_sentences(CORPUS)
        cls.df, cls.cooc, cls.ev, cls.n = count_cooccurrence(cls.sents, cls.matcher)
        cls.typed = extract_all(cls.sents, cls.matcher)

    def test_matcher_nested(self):
        found = self.matcher.find("特困人员救助供养分为集中供养和分散供养。")
        self.assertIn("特困人员救助供养", found)
        self.assertIn("特困人员", found)      # 嵌套概念也命中
        self.assertIn("救助供养", found)

    def test_cooc_edge(self):
        # 原始共现计数(键按码点排序: "救"U+6551 < "特"U+7279)
        self.assertEqual(self.cooc[("救助供养", "特困人员")], 35)
        # 打分: 特困人员出现在全部 47 句, 与任何词 PMI=0, 被 min_pmi 正确过滤;
        # 用有区分度的 (救助供养, 申请) 验证打分链路
        edges, contain = score_edges(self.cooc, self.df, self.n, min_cooc=5, min_pmi=0.1)
        pairs = {(e["source"], e["target"]): e for e in edges}
        self.assertNotIn(("特困人员", "救助供养"), pairs)   # PMI=0 被过滤
        self.assertEqual(pairs[("救助供养", "申请")]["cooc"], 15)
        self.assertGreater(pairs[("救助供养", "申请")]["pmi"], 0.1)
        # 嵌套概念对归为"包含"边, 不占共现边
        ck = {(e["source"], e["target"]) for e in contain}
        self.assertIn(("特困人员救助供养", "特困人员"), ck)
        self.assertIn(("特困人员救助供养", "救助供养"), ck)

    def test_hearst_fenwei_subject_extension(self):
        # "救助供养分为…"的真主体应左扩为"特困人员救助供养"
        rels = {(t["source"], t["target"], t["relation"]) for t in self.typed}
        self.assertIn(("特困人员救助供养", "集中供养", "分为"), rels)
        self.assertIn(("特困人员救助供养", "分散供养", "分为"), rels)
        self.assertNotIn(("救助供养", "集中供养", "分为"), rels)

    def test_hearst_deng_hyponym(self):
        rels = {(t["source"], t["target"], t["relation"]) for t in self.typed}
        self.assertIn(("特困人员", "困难群众", "上位"), rels)
        self.assertIn(("低保对象", "困难群众", "上位"), rels)

    def test_typed_edges_have_evidence(self):
        for t in self.typed:
            self.assertTrue(t["evidence"])
            self.assertGreater(t["cooc"], 0)

    def test_trigger_mining_and_extraction(self):
        from relgraph.patterns import extract_trigger_edges, mine_triggers
        rows = mine_triggers(self.sents, self.matcher, min_pairs=1, min_count=5)
        mined = {r[0] for r in rows}
        self.assertIn("申请", mined)          # 触发词从数据里自动挖出
        edges = extract_trigger_edges(self.sents, self.matcher, ["申请"])
        rels = {(e["source"], e["target"], e["relation"]) for e in edges}
        self.assertIn(("特困人员", "救助供养", "申请"), rels)   # 触发词即关系名

    def test_find_spans_drops_nested(self):
        spans = self.matcher.find_spans("特困人员救助供养分为集中供养。")
        words = [w for _, _, w in spans]
        self.assertIn("特困人员救助供养", words)
        self.assertNotIn("人员", words)       # 嵌套碎片被丢弃
        self.assertNotIn("救助供养", words)   # 被包含于特困人员救助供养

    def test_attrs_extraction(self):
        import os
        import tempfile
        from relgraph.attrs import extract_attributes
        doc = ("特困人员救助供养实施办法\n\n受理条件：本市户籍特困人员\n"
               "供养标准：每人每月不低于1200元\n\n"
               "特困人员是指无劳动能力、无生活来源的老年人。\n"
               "特困人员的认定条件为无劳动能力、无生活来源、无法定赡养抚养义务人。\n"
               "照料护理标准为当地最低工资的30%。\n"
               "小明16岁了。小明今年身高170厘米。\n")
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "doc.md"), "w", encoding="utf-8") as f:
                f.write(doc)
            attrs = extract_attributes(d, self.matcher)
        def aval(c, a):
            return [r["value"] for r in attrs.get(c, []) if r["attr"] == a]
        self.assertTrue(any("无劳动能力" in v for v in aval("特困人员", "定义")))      # ③ 定义
        self.assertTrue(any("无劳动能力" in v for v in aval("特困人员", "认定条件")))  # ② C的A为V
        self.assertTrue(any("30%" in v for v in aval("照料护理标准", "数值")))         # ④ 数值
        self.assertTrue(any("本市户籍" in v for v in aval("特困人员", "受理条件")))    # ① 文档KV归属
        self.assertTrue(any("16岁" in v for v in aval("小明", "年龄")))               # ⑤ 数量谓词
        self.assertTrue(any("170厘米" in v for v in aval("小明", "身高")))            # ⑤ 显式属性名


if __name__ == "__main__":
    unittest.main()

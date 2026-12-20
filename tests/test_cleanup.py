import unittest
from itertools import product

from relgraph.attrs import extract_attributes_from_docs
from relgraph.bootstrap import Support, _witnesses, bootstrap, calibrate
from relgraph.cooccur import count_cooccurrence, score_edges
from relgraph.matcher import Matcher


class AttributeTest(unittest.TestCase):
    def extract(self, text, concepts=("设备",)):
        attrs = extract_attributes_from_docs(iter([("doc", text)]), Matcher(concepts))
        return {(c, row["attr"], row["value"]): row["freq"]
                for c, rows in attrs.items() for row in rows}

    def test_structured_values(self):
        key = "名" * 25
        prefix = "长" * 160
        text = (f"设备\n温度：-3\n编号:7\n**{key}**：{prefix}甲\n{key}：{prefix}乙\n"
                "| 属性 | 内容 |\n| :--- | ---: |\n| 颜色 | 绿色 |\n| 率 | 0% |")
        self.assertEqual(self.extract(text), {
            ("设备", "温度", "-3"): 1, ("设备", "编号", "7"): 1,
            ("设备", "颜色", "绿色"): 1, ("设备", "率", "0%"): 1,
            ("设备", key, prefix + "甲"): 1, ("设备", key, prefix + "乙"): 1})

    def test_contextual_units_and_no_duplicate(self):
        text = ("设备20厘米。设备12公斤。设备的额定功率为15千瓦。设备身高为170厘米。"
                "设备的最大运行环境温度上限为-15.3℃。设备的售价不低于1,200.50元。"
                "设备的状态：好")
        self.assertEqual(self.extract(text), {
            ("设备", "数值", "20厘米"): 1, ("设备", "数值", "12公斤"): 1,
            ("设备", "额定功率", "15千瓦"): 1, ("设备", "身高", "170厘米"): 1,
            ("设备", "最大运行环境温度上限", "-15.3℃"): 1,
            ("设备", "售价", "不低于1,200.50元"): 1, ("设备", "状态", "好"): 1})

    def test_not_every_numeral_is_a_measurement(self):
        text = "设备和人员一起工作。设备属于第二产业。设备在2024年成立。设备为一个整体。"
        self.assertEqual(self.extract(text), {})
        self.assertEqual(self.extract("设备的精度：十纳米。设备的档位：一。"),
                         {("设备", "精度", "十纳米"): 1, ("设备", "档位", "一"): 1})

    def test_topic_in_key_value_only_document(self):
        text = "名称：设备\n颜色：红"
        self.assertEqual(self.extract(text)[("设备", "颜色", "红")], 1)

    def test_ambiguous_topic(self):
        for header in ("甲方和乙方", "乙方和甲方"):
            self.assertEqual(self.extract(header + "\n名称：示例", ["甲方", "乙方"]), {})
        self.assertEqual(self.extract("乙方和甲方\n甲方的名称：示例", ["甲方", "乙方"]),
                         {("甲方", "名称", "示例"): 1})

    def test_evidence(self):
        sentence = "设备的颜色为红色。"
        docs = [("doc", sentence * 2 + "设备的颜色是红色。")]
        row, = extract_attributes_from_docs(docs, Matcher(["设备"]))["设备"]
        self.assertEqual(row["freq"], 3)
        self.assertEqual(row["evidence"], [sentence, "设备的颜色是红色。"])


class CooccurrenceTest(unittest.TestCase):
    def test_same_population(self):
        m = Matcher(["甲方", "乙方", "丙方"])
        sents = ["甲方乙方", "甲方乙方丙方", "空白样本", "  "]
        df, pairs, evidence, n = count_cooccurrence(sents, m, 2, evidence_cap=0)
        self.assertEqual(n, 2)
        self.assertEqual(df, {"甲方": 1, "乙方": 1})
        self.assertEqual(list(evidence.values()), [[]])
        self.assertEqual(score_edges(pairs, df, n, min_cooc=1)[0][0]["pmi"], 1)

    def test_no_implicit_limit(self):
        words = [f"词{i:02d}" for i in range(21)]
        _, pairs, _, _ = count_cooccurrence(["、".join(words)], Matcher(words))
        self.assertEqual(len(pairs), 210)


class SupportTest(unittest.TestCase):
    def test_matching_against_exhaustive_search(self):
        sentences = ["甲", "乙", "丙"]
        for bits in product((0, 1), repeat=9):
            matches = {i: {j for j in range(3) if bits[3*i+j]} for i in range(3)}
            actual = _witnesses(matches, sentences)
            choices = [ids | {None} for ids in matches.values()]
            expected = max(len(set(choice) - {None}) for choice in product(*choices))
            self.assertEqual(len(actual), expected)
            self.assertEqual(len(set(actual.values())), expected)
            for gap, sent in actual.items():
                self.assertIn(sentences.index(sent), matches[gap])

    def test_explicit_policy(self):
        sents = ["甲方负责乙方。", "丙方负责丁方。"]
        m = Matcher(["甲方", "乙方", "丙方", "丁方"])
        seeds = {("甲方", "管理", "乙方")}
        gold = {("丙方", "管理", "丁方")}
        self.assertFalse(bootstrap(sents, m, seeds)[0])
        policy = Support(pairs=1, confirmations=1)
        edges, report = calibrate(sents, m, seeds, gold, support=policy)
        self.assertEqual(report["calibration"][0]["f1"], 1.0)
        self.assertEqual(edges[0]["witnesses"], {"负责": sents[1]})
        self.assertEqual(edges, bootstrap(sents, m, seeds, support=policy)[0])
        with self.assertRaises(ValueError):
            Support(confirmations=0)

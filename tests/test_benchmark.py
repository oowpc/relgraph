import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks.real import benchmark, gap_baseline, prepare, read


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, name, rows):
        path = self.root / name
        with path.open("w", encoding="utf-8") as f:
            for text, facts in rows:
                spo = [dict(subject=a, predicate=r, object={"@value": b, "extra": "限定词"})
                       for a, r, b in facts]
                print(json.dumps(dict(text=text, spo_list=spo)), file=f)
        return path

    def test_held_out(self):
        seed = ("甲城", "管辖", "乙区")
        new = ("甲城", "管辖", "丙区")
        train = self.write("train", [("甲城管理乙区。", [seed])])
        dev = self.write("dev", [("甲城管理乙区。", [seed]),
                                 ("甲城管理丙区。", [seed, new, new])])
        rows, seeds, gold, names = prepare(train, dev, self.root / "work")
        self.assertEqual(len(rows), 1)
        self.assertEqual(seeds, {seed})
        self.assertEqual(gold, {new})
        self.assertEqual(names, {"甲城", "乙区"})
        pred = self.write("pred", [("甲城管理丙区。", [new]), ("甲城管理乙区。", [])])
        report = benchmark(train, dev, self.root / "work", pred)
        self.assertEqual(report["external"]["tp"], 1)
        self.assertEqual(report["train_vocab"]["in_dictionary"], 0)
        self.assertEqual(report["oracle_vocab"]["gap_majority"]["tp"], 1)
        self.assertEqual(report["train_vocab"]["gap_majority"]["fn"], 1)
        with self.assertRaises(ValueError):
            benchmark(train, dev, self.root / "work", train)

    def test_direction_and_ties(self):
        path = self.write("pairs", [("甲城管理乙区", [("甲城", "管辖", "乙区")]),
                                     ("甲城管理丙区", [("丙区", "隶属", "甲城")]),
                                     ("作品出自作者", [("作者", "创作", "作品")])])
        self.assertEqual(gap_baseline(path), {"出自": ("创作", True)})
        self.assertEqual(len(list(read(path))), 3)

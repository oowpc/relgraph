# -*- coding: utf-8 -*-
"""概念定位: 句子级子串集合扫描(纯标准库, 短概念场景下足够快)。"""
import os
import sys

from .textutil import iter_files, read_text, split_sentences


class Matcher:
    def __init__(self, concepts):
        self.concepts = set(concepts)
        self.min_len = min((len(c) for c in self.concepts), default=2)
        self.max_len = max((len(c) for c in self.concepts), default=0)
        self.first_chars = {c[0] for c in self.concepts}

    def find(self, sentence):
        """返回句子中出现的概念集合。允许嵌套:
        '特困人员救助供养' 命中时 '特困人员' 与 '救助供养' 也一并计入。"""
        found = set()
        cs, fc = self.concepts, self.first_chars
        L = len(sentence)
        for i in range(L):
            if sentence[i] not in fc:
                continue
            hi = min(L, i + self.max_len)
            for j in range(i + self.min_len, hi + 1):
                w = sentence[i:j]
                if w in cs:
                    found.add(w)
        return found

    def find_spans(self, sentence):
        """带位置的命中: 返回 [(start, end, concept)]。
        同起点取最长; 丢弃被更长 span 完全包含的嵌套命中
        (共现统计用 find() 需要嵌套, 而空档/触发词分析需要干净的位置序列)。"""
        spans = []
        cs, fc = self.concepts, self.first_chars
        L = len(sentence)
        for i in range(L):
            if sentence[i] not in fc:
                continue
            hi = min(L, i + self.max_len)
            for j in range(i + self.min_len, hi + 1):
                w = sentence[i:j]
                if w in cs:
                    spans.append((i, j, w))
        bystart = {}
        for s, e, w in spans:
            if s not in bystart or e - s > bystart[s][1] - bystart[s][0]:
                bystart[s] = (s, e, w)
        spans = sorted(bystart.values())
        kept = []
        for s, e, w in spans:
            contained = any((s2, e2) != (s, e) and s2 <= s and e <= e2
                            for s2, e2, _ in spans)
            if not contained:
                kept.append((s, e, w))
        return kept


def load_sentences(corpus, exts=("md", "txt")):
    """读入语料并切句, 返回句子列表(物化, 供共现/模式两遍扫描复用)。"""
    if not os.path.exists(corpus):
        raise SystemExit("语料路径不存在: " + corpus)
    sents = []
    n_files = 0
    for path in iter_files(corpus, exts):
        text = read_text(path)
        if text:
            n_files += 1
            sents.extend(split_sentences(text))
    if not sents:
        raise SystemExit("语料为空: " + corpus)
    print("语料文件 %d 个, 句子 %d 句" % (n_files, len(sents)), file=sys.stderr)
    return sents

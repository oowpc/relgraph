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

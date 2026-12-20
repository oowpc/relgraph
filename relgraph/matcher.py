# -*- coding: utf-8 -*-
"""概念定位: 用前缀树扫描词典命中。"""
import os
import sys

from .textutil import iter_files, read_text, split_sentences


class Matcher:
    def __init__(self, concepts):
        self.concepts = set(concepts)
        self.min_len = min((len(c) for c in self.concepts), default=2)
        self.max_len = max((len(c) for c in self.concepts), default=0)
        self._trie = {}
        for word in self.concepts:
            node = self._trie
            for char in word:
                node = node.setdefault(char, {})
            node[None] = word

    def _hits(self, sentence):
        """按起点和长度升序枚举所有命中，无需按全词典最大词长切片。"""
        for i, char in enumerate(sentence):
            node = self._trie.get(char)
            end = i + 1
            while node:
                if None in node:
                    yield i, end, node[None]
                if end == len(sentence):
                    break
                node = node.get(sentence[end])
                end += 1

    def find(self, sentence):
        """返回句子中出现的概念集合，允许嵌套。"""
        return {word for _, _, word in self._hits(sentence)}

    def find_spans(self, sentence, nested=False):
        """默认排除完全被覆盖的跨度，nested=True 保留所有跨度。"""
        if nested:
            return list(self._hits(sentence))
        kept = []
        for start, end, word in self._hits(sentence):
            if kept and end <= kept[-1][1]:
                continue
            if kept and start == kept[-1][0]:
                kept.pop()
            kept.append((start, end, word))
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

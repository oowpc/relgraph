# -*- coding: utf-8 -*-
"""共现统计与边打分(PMI / Dice)。"""
import math
from collections import Counter
from itertools import combinations


def count_cooccurrence(sentences, matcher, max_sent_concepts=None, evidence_cap=3):
    """共用一个句子样本集计算句数、边际频次和联合频次。"""
    if max_sent_concepts is not None and max_sent_concepts < 1:
        raise ValueError("单句概念数上限须为正整数")
    df = Counter()
    cooc = Counter()
    evidence = {}
    n_sent = 0
    for sent in sentences:
        if not sent.strip():
            continue
        found = matcher.find(sent)
        if max_sent_concepts is not None and len(found) > max_sent_concepts:
            continue
        n_sent += 1
        df.update(found)
        for pair in combinations(sorted(found), 2):
            cooc[pair] += 1
            samples = evidence.setdefault(pair, [])
            if len(samples) < evidence_cap and sent.strip() not in samples:
                samples.append(sent.strip())
    return df, cooc, evidence, n_sent


def score_edges(cooc, df, n_sent, min_cooc=5, min_pmi=1.0, min_npmi=None):
    """PMI = log2(cooc*N / (df_a*df_b));  Dice = 2*cooc/(df_a+df_b)
    返回 (共现边, 包含边): 一方是另一方子串的概念对(救助供养⊂特困人员救助供养)
    属于嵌套关系而非语义共现, 单独记为 "包含" 边, 不参与 PMI 过滤。"""
    cooc_edges, contain_edges = [], []
    for (a, b), c in cooc.items():
        if c < min_cooc:
            continue
        if a in b or b in a:
            sup, sub = (a, b) if b in a else (b, a)
            contain_edges.append({"source": sup, "target": sub, "relation": "包含",
                                  "cooc": c, "pmi": None, "dice": None})
            continue
        pmi = math.log2(c * n_sent / (df[a] * df[b]))
        if pmi < min_pmi:
            continue
        # 全语料都同时命中时没有区分度，约定 NPMI 为 0。
        npmi = pmi / math.log2(n_sent / c) if c < n_sent else 0.0
        if min_npmi is not None and npmi < min_npmi:
            continue
        dice = 2 * c / (df[a] + df[b])
        cooc_edges.append({"source": a, "target": b, "relation": "共现",
                           "cooc": c, "pmi": round(pmi, 2), "npmi": round(npmi, 4), "dice": round(dice, 3)})
    cooc_edges.sort(key=lambda e: (-e["cooc"], -e["pmi"]))
    contain_edges.sort(key=lambda e: -e["cooc"])
    return cooc_edges, contain_edges

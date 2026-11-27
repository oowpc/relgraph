# -*- coding: utf-8 -*-
"""共现统计与边打分(PMI / Dice)。"""
import math
from collections import Counter


def count_cooccurrence(sentences, matcher, max_sent_concepts=20, evidence_cap=3):
    """统计概念在同一句中的共现。
    返回 (df, cooc, evidence, n_sent):
      df[(c)]      = 含概念 c 的句子数
      cooc[(a,b)]  = 同时含 a,b 的句子数(a<b)
      evidence     = 每对最多保留 evidence_cap 条证据句
    单句概念数超过 max_sent_concepts 的视为清单/模板句, 不计共现对(防爆)。
    """
    df = Counter()
    cooc = Counter()
    evidence = {}
    n_sent = 0
    for sent in sentences:
        n_sent += 1
        found = matcher.find(sent)
        if not found:
            continue
        for c in found:
            df[c] += 1
        if len(found) < 2 or len(found) > max_sent_concepts:
            continue
        items = sorted(found)
        for x in range(len(items)):
            for y in range(x + 1, len(items)):
                pair = (items[x], items[y])
                cooc[pair] += 1
                if pair in evidence:
                    ev = evidence[pair]
                    if len(ev) < evidence_cap:
                        ev.append(sent.strip())
                else:
                    evidence[pair] = [sent.strip()]
    return df, cooc, evidence, n_sent


def score_edges(cooc, df, n_sent, min_cooc=5, min_pmi=1.0):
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
        dice = 2 * c / (df[a] + df[b])
        cooc_edges.append({"source": a, "target": b, "relation": "共现",
                           "cooc": c, "pmi": round(pmi, 2), "dice": round(dice, 3)})
    cooc_edges.sort(key=lambda e: (-e["cooc"], -e["pmi"]))
    contain_edges.sort(key=lambda e: -e["cooc"])
    return cooc_edges, contain_edges

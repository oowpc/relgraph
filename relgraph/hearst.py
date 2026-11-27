# -*- coding: utf-8 -*-
"""Hearst 模式: 从句子中抽取类型化边(分为/包括/定义/上位/别名)。

只保留两端都在概念表中的边(别名除外, 别名允许指向自由文本节点),
证据句随边携带, 供审校回溯。
"""
import re

KEYS = ("分为", "包括", "是指", "等", "以下简称")

SPLIT_ITEMS = re.compile(r"、|和|及|与")
TRIM_TAIL = re.compile(r"(两|三|四|五|六|七|八|九|十|\d+)?(类|种|形式|情形|类型|方面|方式)$")
TRIM_HEAD = re.compile(r"^(下列|以下|如下|具体|通过|采取|利用)")
LIST_DENG = re.compile(r"((?:[一-鿿]{2,8}、)+)([一-鿿]{2,8})等")
ALIAS_RE = re.compile(r"（以下简称[“\"]?([^”\"，。；）]{2,10})")

# 不能当分为/包括/定义主体的虚词("主要包括…"中的"主要"不是主体)
SUBJ_STOP = {"主要", "同时", "其中", "一是", "二是", "均", "一般", "重点", "基本", "应当"}


def _clean_item(t):
    t = TRIM_HEAD.sub("", t.strip(" ，。；：、“”"))
    t = TRIM_TAIL.sub("", t).strip(" ，。；：、")
    return t


def _extend_left(sent, idx, c, concepts):
    """触发词左边若能拼出更长概念, 主体应取更长者。
    如 '特困人员救助供养分为…' 中 '救助供养分为' 的真主体是 '特困人员救助供养'。"""
    best = c
    for lc in concepts:
        if len(lc) > len(best) and lc.endswith(c) \
                and sent[idx + len(c) - len(lc):idx + len(c)] == lc:
            best = lc
    return best


def extract_typed(sent, found, matcher):
    """单句模式抽取, 返回 typed edge 列表(未去重)。"""
    concepts = matcher.concepts
    edges = []
    out = []

    # 1) C 分为/包括/是指 TAIL
    for trig, rel in (("分为", "分为"), ("包括", "包括"), ("是指", "定义")):
        for c in sorted(found, key=len, reverse=True):   # 长概念优先
            idx = sent.find(c + trig)
            if idx < 0:
                continue
            subj = _extend_left(sent, idx, c, concepts)
            if subj in SUBJ_STOP:
                continue
            tail = re.split(r"[。；;]", sent[idx + len(c) + len(trig):])[0]
            if rel == "定义":
                obj = _clean_item(tail)
                if obj in concepts:
                    out.append((subj, obj, rel))
            else:
                for item in SPLIT_ITEMS.split(tail):
                    item = _clean_item(item)
                    if item in concepts and item != subj:
                        out.append((subj, item, rel))

    # 2) A、B 等 H   (A,B 是 H 的下位)
    for m in LIST_DENG.finditer(sent):
        pos = m.end()            # "等" 之后的位置
        hyper = None
        for c in sorted(concepts, key=len, reverse=True):
            if sent.startswith(c, pos):
                hyper = c
                break
        if not hyper:
            continue
        items = [x for x in m.group(1).split("、") if x] + [m.group(2)]
        for it in items:
            if it in concepts and it != hyper:
                out.append((it, hyper, "上位"))

    # 3) C（以下简称 A）
    idx = sent.find("（以下简称")
    if idx >= 0:
        m = ALIAS_RE.search(sent, idx)
        if m:
            alias = m.group(1).strip()
            head = _clean_item(sent[:idx])          # 被简称的完整名称
            for c in sorted(concepts, key=len, reverse=True):
                if head.endswith(c) and c != alias:
                    out.append((c, alias, "别名"))
                    break

    for s, t, r in out:
        edges.append({"source": s, "target": t, "relation": r,
                      "cooc": 1, "pmi": None, "dice": None, "_ev": sent.strip()})
    return edges


def extract_all(sentences, matcher, evidence_cap=3):
    """全语料模式抽取 + 按 (source,target,relation) 去重计数。"""
    merged = {}
    for sent in sentences:
        if not any(k in sent for k in KEYS):
            continue
        found = matcher.find(sent)
        if not found:
            continue
        for e in extract_typed(sent, found, matcher):
            key = (e["source"], e["target"], e["relation"])
            if key in merged:
                m = merged[key]
                m["cooc"] += 1
                if len(m["evidence"]) < evidence_cap:
                    m["evidence"].append(e["_ev"])
            else:
                e["evidence"] = [e.pop("_ev")]
                merged[key] = e
    edges = list(merged.values())
    edges.sort(key=lambda e: -e["cooc"])
    return edges

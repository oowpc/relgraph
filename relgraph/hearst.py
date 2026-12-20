# -*- coding: utf-8 -*-
"""Hearst 模式: 从句子中抽取类型化边(分为/包括/定义/上位/别名)。

只保留两端都在概念表中的边(别名除外, 别名允许指向自由文本节点),
证据句随边携带, 供审校回溯。
"""
import re

KEYS = ("分为", "包括", "是指", "等", "以下简称")
_ENUM = re.compile(r"[、和及与]")
_ALIAS = re.compile(r"[（(]以下简称[“\"]?([^”\"，。；）)]+)[”\"]?[）)]")


def _items(text, matcher):
    """仅在词典跨度之外断开并列项。"""
    spans = iter(matcher.find_spans(text))
    span = next(spans, None)
    start = 0
    for sep in _ENUM.finditer(text):
        while span and span[1] <= sep.start():
            span = next(spans, None)
        if span and span[0] <= sep.start():
            continue
        yield text[start:sep.start()].strip()
        start = sep.end()
    yield text[start:].strip()


def extract_typed(sent, found, matcher):
    """按概念边界匹配显式语法，单句相同三元组只计一次。"""
    spans = matcher.find_spans(sent)
    ending = {end: (start, word) for start, end, word in spans}
    out = []
    for start, end, word in spans:
        for trig, rel in (("分为", "分为"), ("包括", "包括"), ("是指", "定义")):
            if not sent.startswith(trig, end):
                continue
            tail = re.split(r"[，,。；;！？!?]", sent[end + len(trig):], 1)[0]
            tail = tail.strip(" ：:“”")
            if rel == "定义" or tail in found:
                items = [tail]
            else:
                items = list(_items(tail, matcher))
                # 仅对明确的枚举结构解析引导语及数量后缀，完整词典项优先。
                if len(items) > 1:
                    if items[0] not in found:
                        items[0] = re.sub(r"^(?:以下|下列|如下)[：:]?", "", items[0])
                    if items[-1] not in found:
                        items[-1] = re.sub(r"[一二两三四五六七八九十百零0-9]+(?:类|种|形式|情形|类型|方面|方式)$", "", items[-1])
            for item in items:
                if item in found and item != word:
                    out.append((word, item, rel))

        # 从“等 H”向左沿词典边界回溯 A、B，不限制概念长度。
        if start and sent[start-1] == "等":
            cursor = start - 1
            items = []
            while cursor in ending:
                pos, item = ending[cursor]
                items.append(item)
                if not pos or sent[pos-1] != "、":
                    break
                cursor = pos - 1
            if len(items) >= 2:
                out.extend((x, word, "上位") for x in reversed(items) if x != word)

        alias = _ALIAS.match(sent, end)
        if alias:
            name = alias[1].strip()
            if name and name != word:
                out.append((word, name, "别名"))

    return [dict(source=s, target=t, relation=r, cooc=1, pmi=None,
                 dice=None, _ev=sent.strip()) for s, t, r in dict.fromkeys(out)]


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
                if len(m["evidence"]) < evidence_cap and e["_ev"] not in m["evidence"]:
                    m["evidence"].append(e["_ev"])
            else:
                e["evidence"] = [e.pop("_ev")]
                merged[key] = e
    edges = list(merged.values())
    edges.sort(key=lambda e: -e["cooc"])
    return edges

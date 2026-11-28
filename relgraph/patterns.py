# -*- coding: utf-8 -*-
"""模式自举: 从概念对空档文本中自动发现关系触发词, 并用审定的触发词表抽动词关系边。

流程:
  ① mine_triggers:  概念对之间的空档文本 -> 按"连接的不同的概念对数"排序出候选
  ② 人工审 triggers_candidates.txt, 删掉噪声行
  ③ extract_trigger_edges: 空档恰等于审定触发词的两概念 -> 边(关系=触发词)

词性过滤依赖 jieba(可选): 缺失时退化为不做词性过滤(噪声增多, 靠人审兜底)。
"""
import re
from collections import Counter

# 含这些字的空档是连接词/碎片, 不是谓词触发词
BADCHAR = set("的和或及等是与在有被把就都也不了着呢")
ALLOW_POS = ("v", "p")          # 触发词必须是动词/介词
GAP_RE = re.compile(r"[。；，、！？：（）()《》\s0-9A-Za-z]")

try:
    import jieba.posseg as _pseg
except Exception:
    _pseg = None

_pos_cache = {}


def is_trigger_pos(w):
    """词性过滤: 装了 jieba 才生效, 否则全部放行。"""
    if _pseg is None:
        return True
    if w not in _pos_cache:
        _pos_cache[w] = {x.flag for x in _pseg.lcut(w)}
    return any(f.startswith(ALLOW_POS) for f in _pos_cache[w])


def mine_triggers(sentences, matcher, min_pairs=10, min_count=10):
    """挖候选触发词。返回 [(trigger, pair数, 总次数, (左概念, 右概念, 例句))] 按 pair 数降序。"""
    concepts = matcher.concepts
    gapcnt = Counter()
    gappairs = {}
    gapex = {}
    for sent in sentences:
        sp = matcher.find_spans(sent)
        for a in range(len(sp)):
            s1, e1, w1 = sp[a]
            for b in range(a + 1, len(sp)):
                s2, e2, w2 = sp[b]
                if s2 < e1:
                    continue
                gap = sent[e1:s2]
                if len(gap) > 4:
                    break            # 空档随 b 右移只会更长
                if len(gap) < 2 or GAP_RE.search(gap):
                    continue
                if BADCHAR & set(gap):
                    continue
                if not is_trigger_pos(gap):
                    continue          # 名词性概念挡在中间(标题噪声)也被此规则滤掉
                gapcnt[gap] += 1
                gappairs.setdefault(gap, set()).add((w1, w2))
                if gap not in gapex:
                    gapex[gap] = (w1, w2, sent.strip()[:60])
    rows = [(g, len(ps), gapcnt[g], gapex[g]) for g, ps in gappairs.items()
            if len(ps) >= min_pairs and gapcnt[g] >= min_count]
    rows.sort(key=lambda r: -r[1])
    return rows


def load_triggers(path):
    """读审定触发词表: 每行一个词(或 TSV 首列), # 开头为注释。"""
    trigs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("触发词"):
                continue
            w = re.split(r"[\t ]", line)[0]
            if w:
                trigs.append(w)
    return trigs


def extract_trigger_edges(sentences, matcher, triggers, evidence_cap=3):
    """两概念间空档恰等于触发词 -> 边(source, target, relation=触发词)。"""
    tset = set(triggers)
    merged = {}
    for sent in sentences:
        if not any(t in sent for t in tset):
            continue
        sp = matcher.find_spans(sent)
        for a in range(len(sp)):
            s1, e1, w1 = sp[a]
            for b in range(a + 1, len(sp)):
                s2, e2, w2 = sp[b]
                if s2 < e1:
                    continue
                gap = sent[e1:s2]
                if len(gap) > 4:
                    break
                if gap not in tset:
                    continue
                key = (w1, w2, gap)
                if key in merged:
                    m = merged[key]
                    m["cooc"] += 1
                    if len(m["evidence"]) < evidence_cap:
                        m["evidence"].append(sent.strip())
                else:
                    merged[key] = {"source": w1, "target": w2, "relation": gap,
                                   "cooc": 1, "pmi": None, "dice": None,
                                   "evidence": [sent.strip()]}
    edges = list(merged.values())
    edges.sort(key=lambda e: -e["cooc"])
    return edges

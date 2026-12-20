"""从局部概念对发现连接表达，用审定的表达抽取关系。"""
from collections import Counter, defaultdict

from .contexts import contexts, normalize


def mine_triggers(sentences, matcher, min_pairs=1, min_count=1):
    """按不同概念对数量、总次数降序排列，平分时按文本排序。"""
    counts = Counter()
    pairs = defaultdict(set)
    examples = {}
    for sent in sentences:
        for ctx in contexts(sent, matcher):
            counts[ctx.gap] += 1
            pairs[ctx.gap].add((ctx.left, ctx.right))
            examples.setdefault(ctx.gap, (ctx.left, ctx.right, sent.strip()))
    rows = [(g, len(ps), counts[g], examples[g]) for g, ps in pairs.items()
            if len(ps) >= min_pairs and counts[g] >= min_count]
    return sorted(rows, key=lambda r: (-r[1], -r[2], r[0]))


def load_triggers(path):
    """UTF-8 触发表，每行一个表达或 TSV 首列，允许表达中有空格。"""
    with open(path, encoding="utf-8-sig") as f:
        words = (normalize(line.partition("\t")[0]) for line in f)
        return [w for w in words if w and not w.startswith("#") and w != "触发词"]


def extract_trigger_edges(sentences, matcher, triggers, evidence_cap=3):
    """只对与已审表达完整匹配的空档抽边，每句每个三元组至多计一次。"""
    approved = {normalize(t) for t in triggers}
    merged = {}
    for sent in sentences:
        hits = {(c.left, c.gap, c.right) for c in contexts(sent, matcher)
                if c.gap in approved}
        for key in sorted(hits):
            a, gap, b = key
            if key not in merged:
                merged[key] = dict(source=a, target=b, relation=gap, cooc=0,
                                   pmi=None, dice=None, evidence=[])
            edge = merged[key]
            edge["cooc"] += 1
            evidence = edge["evidence"]
            if len(evidence) < evidence_cap and sent.strip() not in evidence:
                evidence.append(sent.strip())
    return sorted(merged.values(), key=lambda e: -e["cooc"])

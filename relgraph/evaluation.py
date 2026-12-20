"""有向关系的严格匹配评测。标注不依赖词典，漏识别的概念也计入召回率。"""
from collections import Counter


def load_triples(path):
    triples = set()
    with open(path, encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = [v.strip() for v in line.split("\t")]
            if len(fields) != 3 or not all(fields):
                raise ValueError(f"{path}:{i} 需要制表符分隔的 源概念、关系、目标概念")
            triples.add(tuple(fields))
    if not triples:
        raise ValueError(f"{path} 没有有效三元组")
    return triples


def _scores(tp, predicted, actual):
    return dict(tp=tp, fp=predicted - tp, fn=actual - tp,
                precision=tp / predicted if predicted else 0.0,
                recall=tp / actual if actual else 0.0,
                f1=2 * tp / (predicted + actual) if predicted + actual else 0.0)


def evaluate(edges, gold, seeds=()):
    """去重并排除训练种子，返回微平均、分关系指标和错误明细。"""
    excluded = set(seeds)
    actual = set(gold) - excluded
    if not actual:
        raise ValueError("去除种子关系后没有可评测的标注")
    predicted = {(e["source"], e["relation"], e["target"]) for e in edges} - excluded
    hits = predicted & actual
    correct, found, expected = (Counter(r for _, r, _ in group)
                                for group in (hits, predicted, actual))
    return {
        "micro": _scores(len(hits), len(predicted), len(actual)),
        "by_relation": {r: _scores(correct[r], found[r], expected[r])
                        for r in sorted(found.keys() | expected.keys())},
        "false_positives": sorted(predicted - actual),
        "false_negatives": sorted(actual - predicted),
    }

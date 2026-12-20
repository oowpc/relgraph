"""从有方向的种子三元组学习中文关系模式，按不同模式数交叉验证。"""
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from math import fsum, nextafter

from .contexts import contexts
from .evaluation import evaluate, load_triples


@dataclass(frozen=True)
class Support:
    """模式的概念对支持数，以及新关系的不同模式与证据句匹配数。"""
    pairs: int = 2
    confirmations: int = 2

    def __post_init__(self):
        if self.pairs < 1 or self.confirmations < 1:
            raise ValueError("模式支持数和证据匹配数须为正整数")


def _witnesses(matches, sentences):
    """二分图最大匹配。沿增广路重新分配原句，每个模式和文本最多使用一次。"""
    neighbors = {gap: sorted({sentences[i].strip() for i in ids})
                 for gap, ids in matches.items()}
    owner = {}
    assigned = {}
    for root in sorted(neighbors):
        queue = deque([root])
        parent = {}
        while queue:
            gap = queue.popleft()
            for text in neighbors[gap]:
                if text in parent:
                    continue
                parent[text] = gap
                if text in owner:
                    queue.append(owner[text])
                    continue
                # 沿路径回溯到尚未匹配的 root。
                while text is not None:
                    pattern = parent[text]
                    owner[text] = pattern
                    old = assigned.get(pattern)
                    assigned[pattern] = text
                    text = old
                queue.clear()
                break
    return assigned


def load_seeds(path, concepts):
    """UTF-8 TSV，每行：源概念、关系、目标概念。"""
    seeds = load_triples(path)
    for a, rel, b in sorted(seeds):
        if a not in concepts or b not in concepts or a == b:
            raise ValueError(f"{path} 种子两端须为词典内不同概念：{a}, {b}")
        if rel in {"共现", "包含"}:
            raise ValueError(f"{path} 关系名 {rel} 已保留")
    return seeds


def _index(sentences, matcher):
    # 句子编号用于跨模式去重和证据回溯。
    index = defaultdict(lambda: defaultdict(set))
    for i, sent in enumerate(sentences):
        for ctx in contexts(sent, matcher):
            index[ctx.template][ctx.left, ctx.right].add(i)
    return index


def _patterns(index, known, support_limit):
    # 每个概念对投票一次。方向或关系有冲突时，放弃整个模式。
    labels = defaultdict(dict)
    for (a, rel, b), origin in known.items():
        labels[a, b][rel, False] = origin
        labels[b, a][rel, True] = origin
    for gap, pairs in index.items():
        votes = defaultdict(list)
        for pair in pairs:
            for label, (weight, sources) in labels.get(pair, {}).items():
                # 仍检查冲突，但模式不能用自己生成的关系给自己加分。
                if gap in sources:
                    weight = 0.0
                votes[label].append(weight)
        if len(votes) != 1:
            continue
        (rel, reverse), weights = next(iter(votes.items()))
        support = sum(w > 0 for w in weights)
        if support >= support_limit:
            yield dict(gap=gap, relation=rel, reverse=reverse,
                       support=support, pairs=len(pairs),
                       score=fsum(weights) / len(pairs))


def bootstrap(sentences, matcher, seeds, rounds=3, min_score=0.0, *, support=Support()):
    """返回已提升边及审阅报告。sentences 为可索引序列，种子本身不输出。"""
    if rounds < 1:
        raise ValueError("迭代轮数至少为 1")
    if not 0 <= min_score <= 1:
        raise ValueError("关系得分下限须在 [0,1] 内")
    return _learn(sentences, _index(sentences, matcher), seeds, rounds, min_score, support)


def calibrate(sentences, matcher, seeds, gold, rounds=3, *, support=Support()):
    """只在开发集使用。每个决策变化点从相同种子重新学习，避免事后过滤造成泄漏。"""
    if rounds < 1:
        raise ValueError("迭代轮数至少为 1")
    index = _index(sentences, matcher)
    trials = []
    threshold = 0.0
    best = None
    while threshold <= 1:
        edges, report = _learn(sentences, index, seeds, rounds, threshold, support)
        metrics = evaluate(edges, gold, seeds)["micro"]
        trials.append(dict(min_score=threshold, **metrics))
        if best is None or metrics["f1"] > best[0]:
            best = metrics["f1"], edges, report
        if not edges:
            break
        # 低于当前最小入选分数的门槛不会改变任何一轮决策。
        threshold = nextafter(min(e["score"] for e in edges), float("inf"))
    _, edges, report = best
    report["calibration"] = trials
    return edges, report


def _learn(sentences, index, seeds, rounds, min_score, support):
    known = {key: (1.0, frozenset()) for key in seeds}
    learned = []
    history = []
    for step in range(1, rounds + 1):
        patterns = sorted(_patterns(index, known, support.pairs), key=lambda p: p["gap"])
        history.append(patterns)
        scores = {p["gap"]: p["score"] for p in patterns}
        candidates = defaultdict(dict)
        for p in patterns:
            gap, rel = p["gap"], p["relation"]
            for (a, b), ids in index[gap].items():
                if p["reverse"]:
                    a, b = b, a
                if (a, rel, b) not in known and (b, rel, a) not in known:
                    candidates[a, rel, b][gap] = ids

        pending = []
        additions = {}
        for key, matches in sorted(candidates.items()):
            a, rel, b = key
            ids = set().union(*matches.values())
            witnesses = _witnesses(matches, sentences)
            evidence = list(witnesses.values())[:3]
            if len(evidence) < 3:
                for i in sorted(ids):
                    text = sentences[i].strip()
                    if text not in evidence:
                        evidence.append(text)
                    if len(evidence) == 3:
                        break
            score = fsum(scores[g] for g in matches) / len(matches)
            edge = dict(source=a, target=b, relation=rel, cooc=len(ids),
                        evidence=evidence, witnesses=witnesses, pmi=None, dice=None,
                        patterns=list(matches), round=step, score=score)
            if (b, rel, a) in candidates:
                edge["reason"] = "方向冲突"
                pending.append(edge)
            elif len(witnesses) < support.confirmations:
                edge["reason"] = f"不同模式与原句的匹配数不足 {support.confirmations}"
                pending.append(edge)
            elif score < min_score:
                edge["reason"] = "关系得分低于阈值"
                pending.append(edge)
            else:
                learned.append(edge)
                additions[key] = (score, frozenset(matches))
        if not additions:
            break
        known.update(additions)
    return learned, {"min_score": min_score, "support": asdict(support),
                     "rounds": history, "learned": learned, "pending": pending}

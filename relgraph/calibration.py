"""按文本分组留出，学习三元组级的逻辑回归。"""
import hashlib
import json
from collections import Counter, defaultdict
from math import exp, isfinite, log
from pathlib import Path
from tempfile import TemporaryDirectory

from .matcher import Matcher
from .supervised import Classifier, records, train


def split(path, fit, held):
    """相同文本始终进入同一份，保留原始顺序。"""
    with open(path, encoding="utf-8-sig") as src, open(fit, "w", encoding="utf-8") as a, \
            open(held, "w", encoding="utf-8") as b:
        for number, line in enumerate(src, 1):
            try:
                text = json.loads(line)["text"]
                if not isinstance(text, str):
                    raise ValueError
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{number} 标注格式错误") from exc
            bucket = int.from_bytes(hashlib.sha256(text.encode()).digest(), "big") % 10
            (b if bucket == 0 else a).write(line)


class Bag:
    """一个有向三元组的所有提及。只存汇总量与有限条原文。"""
    __slots__ = ("best", "mentions", "documents", "last", "evidence")

    def __init__(self):
        self.best = None
        self.mentions = self.documents = 0
        self.last = None
        self.evidence = []

    def add(self, instance, index, text, cap):
        if self.best is None or instance > self.best:
            self.best = instance
        self.mentions += 1
        if index != self.last:
            self.last = index
            self.documents += 1
            if len(self.evidence) < cap and text not in self.evidence:
                self.evidence.append(text)


def collect(classifier, texts, matcher, cap=3, observe=None, exclude=(), expand=True):
    bags = defaultdict(Bag)
    for index, text in enumerate(texts):
        proposals = list(classifier.proposals(text, matcher, observe, expand=expand))
        accumulate(bags, proposals, index, text, cap, exclude)
    return bags


def accumulate(bags, proposals, index, text, cap, exclude):
    # 与同记录内共享主语或宾语的其他提议比较，允许多值关系。
    maxima = {}
    for (a, r, b), value, *_ in proposals:
        for k in ((a, r, None), (None, r, b)):
            maxima[k] = max(value, maxima.get(k, value))
    for key, value, gap, between, reverse, *extra in proposals:
        if key in exclude:
            continue
        a, r, b = key
        instance = (value, -gap, -between, value == maxima[a, r, None],
                    value == maxima[None, r, b], reverse, *extra)
        bags[key].add(instance, index, text, cap)


def vector(key, bag, stage):
    a, r, b = key
    value, gap, between, top_a, top_b, reverse, *extra = bag.best
    # 带符号的对数分桶，正负小数分开。
    bucket = (int(abs(value)).bit_length() + 1) * ((value > 0) - (value < 0))
    fields = [f"margin={bucket}"]
    if stage >= 2:
        fields.extend(("relation=" + r, f"reverse={reverse}", f"gap={gap.bit_length()}",
                       f"between={between.bit_length()}", f"source={len(a).bit_length()}",
                       f"target={len(b).bit_length()}", f"top_a={top_a}", f"top_b={top_b}"))
    if stage >= 3:
        fields.extend((f"mentions={bag.mentions.bit_length()}",
                       f"documents={bag.documents.bit_length()}"))
    return tuple(fields + extra)


def sigmoid(x):
    z = exp(-abs(x))
    return 1 / (1 + z) if x >= 0 else z / (1 + z)


def logistic(counts):
    """L2 正则逻辑回归。合并相同特征，逐列做带步长限制的 Newton 更新。"""
    columns = defaultdict(list)
    hits = total = 0
    for i, (fields, (pos, n)) in enumerate(counts.items()):
        hits += pos
        total += n
        for f in ("bias", *fields):
            columns[f].append((i, pos, n))
    if not 0 < hits < total:
        raise ValueError("留出集需要同时包含正确和错误的候选，请增加标注数据")
    weights = defaultdict(float)
    weights["bias"] = log(hits / (total - hits))
    logits = [weights["bias"]] * len(counts)
    for _ in range(40):
        largest = 0
        for f, rows in columns.items():
            penalty = int(f != "bias")
            gradient, curvature = -penalty * weights[f], penalty
            for i, pos, n in rows:
                p = sigmoid(logits[i])
                gradient += pos - n * p
                curvature += n * p * (1 - p)
            step = max(-1., min(1., gradient / curvature))
            largest = max(largest, abs(step))
            weights[f] += step
            for i, _, _ in rows:
                logits[i] += step
        if largest < 1e-5:
            break
    return dict(weights)


def probability(weights, fields):
    return sigmoid(weights["bias"] + sum(weights.get(f, 0.) for f in fields))


def cutoff(counts, weights, gold_size, beta):
    """相同概率整体取舍，分母包含没有被召回的金标。"""
    groups = defaultdict(Counter)
    for fields, (hits, size) in counts.items():
        groups[probability(weights, fields)].update(tp=hits, size=size)
    best = tp = size = 0
    threshold = 0.
    for p, group in sorted(groups.items(), reverse=True):
        tp += group["tp"]
        size += group["size"]
        score = tp / (beta * beta * gold_size + size)
        if score > best:
            best, threshold = score, p
    return threshold


def validate_beta(beta):
    if not isfinite(beta) or beta <= 0 or not isfinite(beta * beta):
        raise ValueError("beta 必须为有限正数")


def feature_counts(bags, gold, stage):
    counts = defaultdict(lambda: [0, 0])
    for key, bag in bags.items():
        row = counts[vector(key, bag, stage)]
        row[0] += key in gold
        row[1] += 1
    return counts


def fit(bags, gold, beta=1., stage=3, expand=True):
    validate_beta(beta)
    counts = feature_counts(bags, gold, stage)
    weights = logistic(counts)
    return dict(stage=stage, weights=weights, beta=beta, expand=expand,
                threshold=cutoff(counts, weights, len(gold), beta))


def select(model, bags):
    result = {}
    for key, bag in bags.items():
        p = probability(model["weights"], vector(key, bag, model["stage"]))
        if p >= model["threshold"]:
            a, r, b = key
            result[key] = dict(source=a, relation=r, target=b, probability=p,
                               margin=bag.best[0], evidence=bag.evidence,
                               cooc=bag.documents, pmi=None, dice=None)
    return result


def samples(base, held, classifier, vocabulary=None, expand=True):
    seeds = {fact[:3] for _, facts in records(base) for fact in facts}
    gold = set()

    def texts():
        for text, facts in records(held):
            gold.update(fact[:3] for fact in facts)
            yield text

    matcher = Matcher(classifier.types if vocabulary is None else vocabulary)
    bags = collect(classifier, texts(), matcher, cap=0, exclude=seeds, expand=expand)
    return bags, gold - seeds


def calibrate(path, vocabulary=None, epochs=1, beta=1., stage=3, expand=False, semantics=None):
    validate_beta(beta)
    with TemporaryDirectory() as tmp:
        base, held = Path(tmp) / "fit", Path(tmp) / "held"
        split(path, base, held)
        classifier = Classifier(train(base, vocabulary, epochs, semantics))
        bags, gold = samples(base, held, classifier, vocabulary, expand)
        return fit(bags, gold, beta, stage, expand)

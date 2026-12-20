"""从标注学习实体类型上下文和有向关系的分布式表示。"""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from math import log, sqrt

from .supervised import records


def surroundings(text, span):
    start, end, _ = span
    return ("L" + text[max(0, start-1):start], "R" + text[end:end+1])


def context(text, left, right):
    # 端点外侧和间隔两端，实体名不作为维度。
    gap = text[left[1]:right[0]]
    a, b = surroundings(text, left)[0], surroundings(text, right)[1]
    return (a, b, "A" + gap[:1], "B" + gap[-1:], "C" + gap[:2], "D" + gap[-2:])


def positions(text, name):
    start = text.find(name)
    while start >= 0:
        yield start, start + len(name), name
        start = text.find(name, start + 1)


def learn(path, types, *, disambiguate=True, semantic=True, nested=True):
    if not disambiguate and not semantic:
        return {"nested": nested}
    counts = defaultdict(Counter)
    contexts = defaultdict(Counter)
    relations = defaultdict(Counter)
    for text, facts in records(path):
        for a, r, b, at, bt in facts:
            if disambiguate:
                for name, t in ((a, at), (b, bt)):
                    if name in types:
                        counts[name][t] += 1
                        row = contexts[t]
                        for span in positions(text, name):
                            row.update(surroundings(text, span))
            if semantic and a in types and b in types and a != b:
                for x in positions(text, a):
                    for y in positions(text, b):
                        left, right = sorted((x, y))
                        relations[str(x > y) + r].update(context(text, left, right))
    result = {"nested": nested}
    if disambiguate:
        result["priors"] = {name: dict(c) for name, c in counts.items() if len(c) > 1}
        result["contexts"] = dict(contexts)
        result["vocabulary"] = len(set().union(*contexts.values())) + 1
    if semantic:
        # 正点互信息矩阵，按行归一化后用余弦相似度比较。
        totals = Counter()
        for row in relations.values():
            totals.update(row)
        size = sum(totals.values())
        vectors = {}
        for label, row in relations.items():
            mass = sum(row.values())
            weights = {f: log(n * size / (totals[f] * mass)) for f, n in row.items()
                       if n * size > totals[f] * mass}
            norm = sqrt(sum(v*v for v in weights.values()))
            vectors[label] = {f: v / norm for f, v in weights.items()}
        result["vectors"] = vectors
    return result


class Resolver:
    def __init__(self, data, types):
        self.types = types
        self.nested = data["nested"]
        self.priors = data.get("priors", {})
        self.contexts = data.get("contexts", {})
        self.denoms = {t: sum(row.values()) + data["vocabulary"]
                       for t, row in self.contexts.items()}
        self.vectors = data.get("vectors")

    def resolve(self, text, span):
        """按实体的经验先验与加一平滑的朴素贝叶斯似然计算后验。"""
        name = span[2]
        if name not in self.priors:
            return self.types.get(name, ""), 1.
        scores = {}
        tokens = surroundings(text, span)
        for t, prior in self.priors[name].items():
            score = prior
            for f in tokens:
                score *= (self.contexts[t].get(f, 0) + 1) / self.denoms[t]
            scores[t] = score
        best = min(scores, key=lambda t: (-scores[t], t))
        return best, scores[best] / sum(scores.values())

    def similarity(self, text, left, right, relation, reverse):
        row = self.vectors.get(str(reverse) + relation, {})
        tokens = context(text, left, right)
        return min(1., sum(row.get(f, 0.) for f in tokens) / sqrt(len(tokens)))

    def proposals(self, classifier, text, matcher, observe, expand):
        for base, boundary, sense, semantic, *_ in self.generate(classifier, text, matcher, observe, expand):
            yield base + boundary + sense + semantic

    def generate(self, classifier, text, matcher, observe=None, expand=False, include_majority=False):
        """消融时复用同一提及对的分类分数，区分众数与上下文类型。"""
        from .supervised import features
        maximal = matcher.find_spans(text)
        ranks = {s: i for i, s in enumerate(maximal)}
        starts = [s[0] for s in maximal]
        ends = [s[1] for s in maximal]
        spans = matcher.find_spans(text, nested=True) if self.nested else maximal
        resolved = {s: self.resolve(text, s) for s in spans}
        for i, left in enumerate(spans):
            a = left[2]
            for j in range(i + 1, len(spans)):
                right = spans[j]
                b = right[2]
                if a == b:
                    continue
                overlap = left[1] > right[0]
                original = left in ranks and right in ranks and not overlap
                if not original and not self.nested:
                    continue
                if original:
                    between = ranks[right] - ranks[left] - 1
                else:
                    # 最长跨度的起止坐标均严格递增，只计间隔内完整跨度。
                    between = max(0, bisect_right(ends, right[0]) - bisect_left(starts, left[1]))
                # 有交集时没有间隔，外部上下文取并集边界。
                end = max(left[1], right[1])
                projected = (max(left[1], right[0]), end, b) if overlap else right
                at, ap = resolved[left]
                bt, bp = resolved[right]
                pair = at, bt
                majority = self.types.get(a, ""), self.types.get(b, "")
                if observe:
                    observe(a, b, pair in classifier.models)
                pairs = [pair]
                if include_majority and majority != pair:
                    pairs.append(majority)
                for current in pairs:
                    if current not in classifier.models:
                        continue
                    feats = features(text, left, projected, between)
                    for r, reverse, score in classifier.score(current, feats, expand):
                        key = (b, r, a) if reverse else (a, r, b)
                        base = (key, score, max(0, right[0]-left[1]), between, reverse)
                        boundary = () if original else ("overlap" if overlap else "nested",)
                        sense = () if ap * bp == 1 else (f"type={int(-log(ap*bp, 2))}", "ambiguous")
                        semantic = ()
                        if self.vectors is not None:
                            sim = self.similarity(text, left, right, r, reverse)
                            semantic = (f"cos={int(-log(sim, 2)) if sim else 'none'}",)
                        yield base, boundary, sense, semantic, current == majority, current == pair

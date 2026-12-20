"""按实体类型对训练的多标签平均感知机，训练和推理只使用标准库。"""
import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from .matcher import Matcher

FORMAT = "relgraph-averaged-perceptron-v1"


def records(path):
    """读取 DuIE/CMeIE 风格的标注行，匿名类型也可训练。"""
    with open(path, encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if not isinstance(row["text"], str) or not isinstance(row["spo_list"], list):
                    raise ValueError("需要字符串 text 与列表 spo_list")
                facts = []
                for spo in row["spo_list"]:
                    obj = spo["object"]
                    typ = spo.get("object_type", "")
                    if isinstance(obj, dict):
                        obj = obj["@value"]
                    if isinstance(typ, dict):
                        typ = typ.get("@value", "")
                    a, r, b = (" ".join(x.split()) for x in (spo["subject"], spo["predicate"], obj))
                    at = spo.get("subject_type", "")
                    if not isinstance(at, str) or not isinstance(typ, str):
                        raise ValueError("实体类型必须为字符串")
                    if r in {"共现", "包含"}:
                        raise ValueError(f"保留关系名 {r}")
                    if a and r and b:
                        facts.append((a, r, b, at, typ))
                yield row["text"], facts
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"{path}:{line_no} 标注格式错误") from exc


def candidates(text, matcher):
    """同记录内有序、互不重叠且实体名不同的提及对，允许跨越其他提及。"""
    spans = matcher.find_spans(text)
    for (i, left), (j, right) in combinations(enumerate(spans), 2):
        if left[1] <= right[0] and left[2] != right[2]:
            yield left, right, j - i - 1


def features(text, left, right, between):
    """字符边界 n-gram 与相对位置，位置按对数分桶，不使用特定关系词表。"""
    start, end, a = left
    pos, stop, b = right
    order = 3
    result = ["bias", f"distance={(pos - end).bit_length()}", f"mentions={between.bit_length()}",
              f"start={start == 0}", f"end={stop == len(text)}",
              "pair=" + a[-1] + b[-1]]
    for tag, part, suffix in (("before", text[max(0, start-order):start], True), ("after", text[stop:stop+order], False),
                              ("left", a, True), ("right", b, True),
                              ("begin", text[end:min(pos, end+order)], False),
                              ("finish", text[max(end, pos-order):pos], True)):
        for n in range(1, min(order, len(part)) + 1):
            result.append(tag + "=" + (part[-n:] if suffix else part[:n]))
    return result


def _schema(path, vocabulary):
    # 同名实体类型取训练集众数，平票按名称处理。预测不读取标注。
    counts = defaultdict(Counter)
    triples = set()
    for _, facts in records(path):
        for a, r, b, at, bt in facts:
            counts[a][at] += 1
            counts[b][bt] += 1
            triples.add((a, r, b))
    if vocabulary is None:
        vocabulary = {word for word in counts if len(word) >= 2}
    types = {word: min(c, key=lambda t: (-c[t], t)) for word, c in counts.items()
             if word in vocabulary}
    schema = defaultdict(set)
    for a, r, b in triples:
        if a in types and b in types and a != b:
            schema[types[a], types[b]].add((r, False))
            schema[types[b], types[a]].add((r, True))
    if not schema:
        raise ValueError("训练集与词典没有可用的关系")
    return types, {key: sorted(labels) for key, labels in sorted(schema.items())}


class _Trainer:
    """按样本时间戳累积稀疏更新，等价于对每次更新后的权重取均值。"""
    def __init__(self, labels):
        self.labels = labels
        self.steps = 0
        self.weights = defaultdict(dict)

    def update(self, feats, a, b, gold):
        scores = [0] * len(self.labels)
        for f in feats:
            for i, (weight, _) in self.weights.get(f, {}).items():
                scores[i] += weight
        for i, (r, reverse) in enumerate(self.labels):
            positive = ((b, r, a) if reverse else (a, r, b)) in gold
            if positive == (scores[i] > 0):
                continue
            delta = 1 if positive else -1
            for f in feats:
                w = self.weights[f].setdefault(i, [0, 0])
                w[0] += delta
                w[1] += delta * self.steps
        self.steps += 1

    def finish(self):
        return {"labels": self.labels,
                "weights": {f: [(i, w - total / self.steps) for i, (w, total) in row.items()]
                            for f, row in self.weights.items()}}


def train(path, vocabulary=None, epochs=1, semantics=None):
    if epochs < 1:
        raise ValueError("epochs 须为正整数")
    types, schema = _schema(path, vocabulary)
    matcher = Matcher(types if vocabulary is None else vocabulary)
    models = {key: _Trainer(labels) for key, labels in schema.items()}
    for _ in range(epochs):
        for text, facts in records(path):
            gold = {(a, r, b) for a, r, b, _, _ in facts}
            for left, right, between in candidates(text, matcher):
                a, b = left[2], right[2]
                model = models.get((types.get(a, ""), types.get(b, "")))
                if model:
                    model.update(features(text, left, right, between), a, b, gold)
    if not any(model.weights for model in models.values()):
        raise ValueError("没有可对齐的正例，请检查词典和实体位置")
    data = {"format": FORMAT, "types": types, "epochs": epochs,
            "examples": sum(model.steps for model in models.values()),
            "models": [[a, b, model.finish()] for (a, b), model in models.items() if model.weights]}
    if semantics:
        from .semantics import learn
        data["semantics"] = learn(path, types, **semantics)
    return data


class Classifier:
    def __init__(self, data):
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            raise ValueError("不支持的关系模型版本")
        if not isinstance(data.get("types"), dict) or not data["types"] or not data.get("models"):
            raise ValueError("缺少训练实体类型或分类权重")
        self.calibration = data.get("calibration")
        self.types = data["types"]
        self.semantics = None
        if data.get("semantics") is not None:
            from .semantics import Resolver
            self.semantics = Resolver(data["semantics"], self.types)
        self.models = {(a, b): model for a, b, model in data["models"]}
        # 每次学习都更新 bias。未对齐过正例的标签恒为零，不能参与排名。
        self.active = {key: sorted(i for i, _ in model["weights"]["bias"])
                       for key, model in self.models.items()}

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def proposals(self, text, matcher, observe=None, expand=False):
        """每个提及对保留正分标签，扩展模式还保留并列最高分。"""
        if self.semantics:
            yield from self.semantics.proposals(self, text, matcher, observe, expand)
            return
        for left, right, between in candidates(text, matcher):
            a, b = left[2], right[2]
            pair = self.types.get(a, ""), self.types.get(b, "")
            model = self.models.get(pair)
            if observe is not None:
                observe(a, b, model is not None)
            if not model:
                continue
            for relation, reverse, value in self.score(pair, features(text, left, right, between), expand):
                key = (b, relation, a) if reverse else (a, relation, b)
                yield key, value, right[0] - left[1], between, reverse

    def score(self, pair, feats, expand=False):
        model = self.models[pair]
        scores = [0.0] * len(model["labels"])
        for f in feats:
            for i, weight in model["weights"].get(f, ()):
                scores[i] += weight
        active = self.active[pair]
        best = max(scores[i] for i in active) if expand else None
        for i in active:
            relation, reverse = model["labels"][i]
            value = scores[i]
            if value > 0 or value == best:
                yield relation, reverse, value

    def predict(self, text, matcher, observe=None):
        """第一阶段的正分三元组和分数。跨记录校准请用 extract。"""
        predictions = {}
        for key, value, *_ in self.proposals(text, matcher, observe):
            predictions[key] = max(predictions.get(key, 0), value)
        return predictions

    def extract(self, texts, matcher, evidence_cap=3, observe=None):
        if self.calibration is not None:
            from .calibration import collect, select
            bags = collect(self, texts, matcher, evidence_cap, observe,
                           expand=self.calibration.get("expand", True))
            return list(select(self.calibration, bags).values())
        edges = {}
        for text in texts:
            for key, value in self.predict(text, matcher, observe).items():
                a, r, b = key
                if key not in edges:
                    edges[key] = dict(source=a, relation=r, target=b, margin=value,
                                      evidence=[], cooc=0, pmi=None, dice=None)
                edge = edges[key]
                edge["cooc"] += 1
                if value > edge["margin"]:
                    edge["margin"] = value
                if len(edge["evidence"]) < evidence_cap and text not in edge["evidence"]:
                    edge["evidence"].append(text)
        return list(edges.values())


def main(argv=None):
    from .concepts import load_concepts
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("train", help="带 text 和 spo_list 的 JSON Lines")
    ap.add_argument("--concepts", help="限定概念词典，默认取训练标注中的多字实体")
    ap.add_argument("--calibrate", action="store_true", help="训练留出校准器")
    ap.add_argument("--expand-candidates", action="store_true", help="校准时增加每对提及得分最高的候选")
    ap.add_argument("--calibration-features", choices=("margin", "context", "pooled"),
                    help="校准特征，默认 pooled")
    ap.add_argument("--nested", action="store_true", help="校准时加入嵌套及交叠提及")
    ap.add_argument("--context-vectors", action="store_true", help="使用方向敏感的 PPMI 关系向量")
    ap.add_argument("--resolve-types", action="store_true", help="使用上下文后验选择实体类型")
    ap.add_argument("--beta", type=float, help="校准阈值优化 F-beta")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--out", required=True, help="输出模型 JSON")
    args = ap.parse_args(argv)
    try:
        if any(Path(args.out).resolve() == Path(p).resolve() for p in (args.train, args.concepts) if p):
            ap.error("模型输出不能覆盖输入数据")
        semantics = None
        if args.nested or args.context_vectors or args.resolve_types:
            semantics = dict(nested=args.nested, semantic=args.context_vectors,
                             disambiguate=args.resolve_types)
        if not args.calibrate and (args.beta is not None or args.expand_candidates
                                   or args.calibration_features or semantics):
            ap.error("校准参数需要配合 --calibrate 使用")
        vocab = load_concepts(args.concepts) if args.concepts else None
        if args.calibrate:
            from .calibration import calibrate
            beta = args.beta if args.beta is not None else 1.
            stage = {"margin": 1, "context": 2, "pooled": 3}[args.calibration_features or "pooled"]
            calibration = calibrate(args.train, vocab, args.epochs, beta, stage, args.expand_candidates, semantics)
        model = train(args.train, vocab, args.epochs, semantics)
        if args.calibrate:
            model["calibration"] = calibration
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(model, f, ensure_ascii=False, separators=(",", ":"))
        print(f"训练提及对 {model['examples']}，类型组合 {len(model['models'])}")
    except (ValueError, OSError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()

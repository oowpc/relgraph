"""在相同词典和基础模型下比较跨度、关系向量与概率类型。"""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json

from benchmarks.real import prepare, score
from relgraph.calibration import Bag, accumulate, fit, select, split
from relgraph.matcher import Matcher
from relgraph.semantics import learn, Resolver
from relgraph.supervised import Classifier, records, train


def collect(classifier, resolver, texts, seeds):
    matcher = Matcher(classifier.types)
    bags = {k: defaultdict(Bag) for k in ("baseline", "nested", "semantic", "types", "combined")}
    for index, text in enumerate(texts):
        groups = defaultdict(list)
        stream = resolver.generate(classifier, text, matcher, include_majority=True)
        for base, boundary, sense, semantic, majority, resolved in stream:
            if majority:
                groups["nested"].append(base + boundary)
                if not boundary:
                    groups["baseline"].append(base)
                    groups["semantic"].append(base + semantic)
            if resolved:
                groups["combined"].append(base + boundary + sense + semantic)
                if not boundary:
                    groups["types"].append(base + sense)
        for name, proposals in groups.items():
            accumulate(bags[name], proposals, index, text, 0, seeds)
    return bags


def sample(path, held, classifier, resolver):
    seeds = {f[:3] for _, facts in records(path) for f in facts}
    rows = list(records(held))
    gold = {f[:3] for _, facts in rows for f in facts} - seeds
    return collect(classifier, resolver, (t for t, _ in rows), seeds), gold


def test_sample(path, dev, classifier, resolver):
    with TemporaryDirectory() as tmp:
        rows, seeds, gold, names = prepare(path, dev, Path(tmp))
    if names != set(classifier.types):
        raise ValueError("词典不一致")
    return collect(classifier, resolver, (t for t, _ in rows), seeds), gold


def evaluate(training, validation):
    examples, labels = training
    bags, gold = validation
    results = {}
    for name, group in bags.items():
        model = fit(examples[name], labels, expand=False)
        predicted = set(select(model, group))
        if name == "baseline":
            baseline = predicted
        results[name] = dict(candidates=len(group), covered=len(set(group) & gold),
                             metrics=score(predicted, gold), threshold=model["threshold"],
                             recovered=len((predicted - baseline) & gold),
                             lost=len((baseline - predicted) & gold))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training")
    parser.add_argument("dev")
    parser.add_argument("model")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        base, held = Path(tmp) / "fit", Path(tmp) / "held"
        split(args.training, base, held)
        clf = Classifier(train(base))
        training = sample(base, held, clf, Resolver(learn(base, clf.types), clf.types))
    clf = Classifier.load(args.model)
    validation = test_sample(args.training, args.dev, clf, Resolver(learn(args.training, clf.types), clf.types))
    print(json.dumps(evaluate(training, validation), indent=2))

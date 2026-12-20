"""从训练留出数据拟合各消融版本，对独立验证集整行计分。"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.real import prepare, score
from relgraph.calibration import (collect, cutoff, feature_counts, fit, probability,
                                  samples, select, split, vector)
from relgraph.matcher import Matcher
from relgraph.supervised import Classifier, train


def variants(base, held, classifier):
    bags, gold = samples(base, held, classifier)
    models = {name: fit(bags, gold, stage=i)
              for i, name in enumerate(("margin", "context", "pooled"), 1)}
    pooled = models["pooled"]
    threshold = cutoff(feature_counts(bags, gold, pooled["stage"]), pooled["weights"], len(gold), .5)
    models["precision"] = dict(pooled, beta=.5, threshold=threshold)
    del bags
    positive, gold = samples(base, held, classifier, expand=False)
    models["positive_only"] = fit(positive, gold, expand=False)
    return models


def evaluate(training, dev, classifier, models):
    with TemporaryDirectory() as tmp:
        rows, seeds, gold, names = prepare(training, dev, Path(tmp))
    if set(classifier.types) != names:
        raise ValueError("模型与训练词典不一致")
    matcher = Matcher(names)
    bags = collect(classifier, (t for t, _ in rows), matcher, cap=0, exclude=seeds)
    baseline = {k for k, b in bags.items() if b.best[0] > 0}
    result = dict(gold=len(gold), baseline=score(baseline, gold),
                  expanded=score(set(bags), gold))
    for name, model in models.items():
        if not model["expand"]:
            positive = collect(classifier, (t for t, _ in rows), matcher, cap=0,
                               exclude=seeds, expand=False)
            if set(positive) != baseline:
                raise ValueError("正分候选不一致")
            result[name] = dict(metrics=score(set(select(model, positive)), gold),
                                threshold=model["threshold"])
            continue
        predicted = set(select(model, bags))
        error = sum((probability(model["weights"], vector(k, b, model["stage"]))
                     - int(k in gold)) ** 2 for k, b in bags.items())
        result[name] = dict(metrics=score(predicted, gold), threshold=model["threshold"],
                            brier=error / len(bags) if bags else None,
                            recovered=len((predicted - baseline) & gold),
                            lost=len((baseline - predicted) & gold))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training")
    parser.add_argument("dev")
    parser.add_argument("model", help="训练一轮的全量基础模型")
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        base, held = Path(folder) / "fit", Path(folder) / "held"
        split(args.training, base, held)
        models = variants(base, held, Classifier(train(base)))
    print(json.dumps(evaluate(args.training, args.dev, Classifier.load(args.model), models), indent=2))

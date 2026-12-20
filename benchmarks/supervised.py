"""用与 benchmarks.real 相同的词典和新事实口径测量监督式分支。"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from benchmarks.real import prepare, score
from relgraph.hearst import extract_all
from relgraph.matcher import Matcher, load_sentences
from relgraph.supervised import Classifier


def measure(train, dev, model):
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        rows, seeds, gold, names = prepare(train, dev, folder)
        sentences = load_sentences(str(folder / "corpus.txt"))
    index = Matcher(names)
    classifier = Classifier.load(model)
    if set(classifier.types) != names:
        raise ValueError("模型词典与训练集不一致")
    rules = {(e["source"], e["relation"], e["target"])
             for e in extract_all(sentences, index)}
    targets = {(a, b) for a, _, b in gold}
    reachable = set()
    eligible = set()
    counts = [0, 0]

    def observe(a, b, supported):
        counts[0] += 1
        counts[1] += int(supported)
        for key in ((a, b), (b, a)):
            if key in targets:
                reachable.add(key)
                if supported:
                    eligible.add(key)

    def coverage(pairs):
        return sum((a, b) in pairs for a, _, b in gold)

    def evaluate(texts):
        reachable.clear()
        eligible.clear()
        counts[:] = [0, 0]
        start = perf_counter()
        edges = classifier.extract(texts, index, observe=observe)
        predictions = {(e["source"], e["relation"], e["target"]) for e in edges}
        return dict(mention_pairs=counts[0], eligible_pairs=counts[1],
                    reachable=coverage(reachable), eligible=coverage(eligible),
                    metrics=score(predictions - seeds, gold),
                    with_rules=score((predictions | rules) - seeds, gold),
                    seconds=round(perf_counter() - start, 3))

    return dict(documents=len(rows), dictionary=len(names), gold=len(gold),
                sentence=evaluate(sentences), record=evaluate(t for t, _ in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train")
    parser.add_argument("dev")
    parser.add_argument("model")
    args = parser.parse_args()
    print(json.dumps(measure(args.train, args.dev, args.model), indent=2))

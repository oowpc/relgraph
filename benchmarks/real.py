"""Offline corpus-level relation benchmark for DuIE / CMeIE JSON Lines."""
import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path


def clean(text):
    return " ".join(text.split())


def read(path):
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            row = json.loads(line)
            facts = set()
            for spo in row["spo_list"]:
                key = tuple(map(clean, (spo["subject"], spo["predicate"], spo["object"]["@value"])))
                if all(key):
                    facts.add(key)
            yield row["text"], facts


def prepare(train, dev, folder):
    seen = set()
    seeds = set()
    counts = Counter()
    for text, facts in read(train):
        seen.add(text)
        seeds.update(facts)
        for a, _, b in facts:
            counts.update((a, b))
    names = {word for word in counts if len(word) >= 2}
    usable = {(a, r, b) for a, r, b in seeds if a in names and b in names and a != b}
    rows = [(text, facts) for text, facts in read(dev) if text not in seen]
    if not rows or len({t for t, _ in rows}) != len(rows):
        raise ValueError("需要非空且文本唯一的验证集")
    gold = set().union(*(facts for _, facts in rows)) - seeds
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "dict.tsv").open("w", encoding="utf-8") as f:
        for name in sorted(names):
            f.write(f"{name}\t{counts[name]}\n")
    with (folder / "seeds.tsv").open("w", encoding="utf-8") as f:
        for fact in sorted(usable):
            f.write("\t".join(fact) + "\n")
    (folder / "corpus.txt").write_text("".join(t + "\n" for t, _ in rows), encoding="utf-8")
    return rows, seeds, gold, names


def profile(folder, repeats):
    # Each run measures a new Linux interpreter, including imports and output I/O.
    import time
    samples = []
    size = len((folder / "corpus.txt").read_text(encoding="utf-8"))
    program = ("import resource,sys; from relgraph.cli import main; main(); "
               "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)")
    for _ in range(repeats):
        cmd = [sys.executable, "-c", program, "--concepts", folder / "dict.tsv",
               "--seeds", folder / "seeds.tsv", "--corpus", folder / "corpus.txt"]
        with tempfile.TemporaryDirectory(dir=folder) as dest:
            start = time.perf_counter()
            result = subprocess.run(cmd + ["--out", dest], stdout=subprocess.PIPE, check=True)
            elapsed = time.perf_counter() - start
            rss = int(result.stdout.splitlines()[-1])
            if not (Path(dest) / "graph.html").stat().st_size:
                raise ValueError("empty output")
            samples.append(dict(seconds=round(elapsed, 3), peak_KiB=rss))
            print(samples[-1], file=sys.stderr, flush=True)
    median = statistics.median(r["seconds"] for r in samples)
    return dict(chars=size, runs=samples, median_seconds=median,
                chars_per_second=round(size / median), max_MiB=max(r["peak_KiB"] for r in samples)/1024)


def score(predicted, actual):
    from relgraph.evaluation import _scores
    return _scores(len(predicted & actual), len(predicted), len(actual))


def gap_baseline(train):
    """Train-only majority (label, direction) per literal gap with unambiguous offsets."""
    from collections import defaultdict
    from relgraph.contexts import normalize
    votes = defaultdict(Counter)
    for text, facts in read(train):
        for a, r, b in facts:
            if a == b or text.count(a) != 1 or text.count(b) != 1:
                continue
            reverse = text.index(a) > text.index(b)
            left, right = (b, a) if reverse else (a, b)
            gap = normalize(text[text.index(left) + len(left):text.index(right)])
            if gap:
                votes[gap][r, reverse] += 1
    model = {}
    for gap, labels in votes.items():
        top = labels.most_common(2)
        if len(top) == 1 or top[0][1] > top[1][1]:
            model[gap] = top[0][0]
    return model


def ablate(folder, names, seeds, gold, model):
    from relgraph.bootstrap import Support, _index, _learn, load_seeds
    from relgraph.cooccur import count_cooccurrence, score_edges
    from relgraph.contexts import contexts
    from relgraph.hearst import extract_all
    from relgraph.matcher import Matcher, load_sentences

    matcher = Matcher(names)
    valid = load_seeds(folder / "seeds.tsv", names)
    sentences = load_sentences(str(folder / "corpus.txt"))
    df, counts, _, n = count_cooccurrence(sentences, matcher, evidence_cap=0)
    selected, _ = score_edges(counts, df, n)
    rules = {(e["source"], e["relation"], e["target"]) for e in extract_all(sentences, matcher)}

    def pair(a, b):
        return tuple(sorted((a, b)))

    actual_pairs = {pair(a, b) for a, _, b in gold}
    seen_pairs = {pair(a, b) for a, _, b in seeds}
    pairs = {
        "all_same_sentence": set(counts),
        "default_pmi": {pair(e["source"], e["target"]) for e in selected},
    }
    # Pair detection ignores directions and excludes train pairs on both sides.
    pair_scores = {k: score(v - seen_pairs, actual_pairs - seen_pairs) for k, v in pairs.items()}
    reachable = sum(pair(a, b) in counts for a, _, b in gold)
    del counts, selected, pairs
    index = _index(sentences, matcher)
    gap_predictions = set()
    for sent in sentences:
        for ctx in contexts(sent, matcher):
            if ctx.gap in model:
                r, reverse = model[ctx.gap]
                a, b = ctx.left, ctx.right
                gap_predictions.add((b, r, a) if reverse else (a, r, b))
    context_pairs = {pair(a, b) for mapping in index.values() for a, b in mapping}
    result = {
        "dictionary": len(names), "sentences": n, "usable_seeds": len(valid),
        "in_dictionary": sum(a in names and b in names for a, _, b in gold),
        "cooccurring": reachable,
        "context_reachable": sum(pair(a, b) in context_pairs for a, _, b in gold),
        "pairs": pair_scores, "rules": score(rules - seeds, gold),
        "gap_majority": score(gap_predictions - seeds, gold), "variants": {},
    }
    for rounds, policy in [(1, Support()), (3, Support()), (3, Support(1, 2)),
                           (3, Support(2, 1)), (3, Support(1, 1))]:
        learned, report = _learn(sentences, index, valid, rounds, 0.0, policy)
        predictions = {(e["source"], e["relation"], e["target"]) for e in learned}
        key = f"rounds{rounds}_pairs{policy.pairs}_confirm{policy.confirmations}"
        result["variants"][key] = {
            "patterns": [len(row) for row in report["rounds"]],
            "pending": len(report["pending"]),
            "learned": score(predictions - seeds, gold),
            "combined": score((predictions | rules) - seeds, gold),
        }
    return result


def external_scores(external, seeds, names, gold):
    predicted = external - seeds
    restricted = {t for t in predicted if t[0] in names and t[2] in names}
    return {"external": score(predicted, gold),
            "external_filtered_to_train_vocab": score(restricted, gold)}


def benchmark(train, dev, folder, predictions=None):
    rows, seeds, gold, names = prepare(train, dev, folder)
    if not gold:
        raise ValueError("没有可评测的新三元组")
    model = gap_baseline(train)
    result = {"documents": len(rows), "train_facts": len(seeds), "gold": len(gold)}
    result["inputs"] = {}
    for key, path in [("train", train), ("dev", dev), ("predictions", predictions)]:
        if path:
            result["inputs"][key] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if predictions:
        records = list(read(predictions))
        by_text = dict(records)
        if len(records) != len(by_text) or set(by_text) != {text for text, _ in read(dev)}:
            raise ValueError("预测与验证集文本集合不一致")
        external = set().union(*(by_text[text] for text, _ in rows))
        result.update(external_scores(external, seeds, names, gold))
    result["train_vocab"] = ablate(folder, names, seeds, gold, model)
    augmented = names | {x for _, facts in rows for a, _, b in facts for x in (a, b) if len(x) >= 2}
    result["oracle_vocab"] = ablate(folder, augmented, seeds, gold, model)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("train", type=Path)
    ap.add_argument("dev", type=Path)
    ap.add_argument("--predictions", type=Path)
    ap.add_argument("--repeats", type=int, default=0)
    args = ap.parse_args()
    if args.repeats < 0:
        ap.error("repeats must be nonnegative")
    with tempfile.TemporaryDirectory() as dest:
        folder = Path(dest)
        result = benchmark(args.train, args.dev, folder, args.predictions)
        if args.repeats:
            result["profile"] = profile(folder, args.repeats)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""relgraph 命令行入口: 概念 + 语料 -> 概念图。"""
from __future__ import annotations

import argparse
import json
import os

from . import __version__
from .concepts import load_concepts
from .cooccur import count_cooccurrence, score_edges
from .hearst import extract_all
from .matcher import Matcher, load_sentences
from .viz import render_html


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="relgraph",
        description="概念关系发现: 概念表 + 语料 -> 共现边 + Hearst 类型化边 -> 交互式概念图")
    ap.add_argument("--concepts",
                    help="概念表，提供 --model 时可省略并使用模型词典")
    ap.add_argument("--corpus", required=True, help="语料目录或文件")
    ap.add_argument("--out", default="out_graph", help="输出目录(默认 ./out_graph)")
    ap.add_argument("--exts", default="md,txt", help="语料扩展名(默认 md,txt)")
    ap.add_argument("--min-cooc", type=int, default=5, help="共现边最小共现句数(默认 5)")
    ap.add_argument("--min-pmi", type=float, default=1.0, help="共现边最小 PMI(默认 1.0)")
    ap.add_argument("--max-sent-concepts", type=int,
                    help="仅在共现统计中排除超过此概念数的句子，默认不限")
    ap.add_argument("--top-edges", type=int, default=400, help="可视化最大边数(默认 400)")
    ap.add_argument("--title", default="relgraph 概念图", help="图标题")
    ap.add_argument("--discover-patterns", action="store_true",
                    help="模式自举: 挖候选触发词表后退出(不出图)")
    ap.add_argument("--triggers", default="",
                    help="审定的触发词表(一行一词); 提供后按触发词抽动词关系边")
    ap.add_argument("--min-pairs", type=int, default=1, help="挖掘: 触发词最少连接的概念对数(默认 1)")
    ap.add_argument("--min-count", type=int, default=1, help="挖掘: 触发词最少出现次数(默认 1)")
    ap.add_argument("--version", action="version", version="relgraph " + __version__)
    ap.add_argument("--min-npmi", type=float, help="共现边额外的归一化 PMI 下限 [-1,1]")
    ap.add_argument("--model", help="监督式关系分类模型 JSON，结果合入类型化边")
    ap.add_argument("--scope", choices=("line", "sentence"), help="监督候选范围，默认每行一条记录")
    ap.add_argument("--seeds", help="有向关系种子 TSV，启用迭代模式学习")
    ap.add_argument("--min-pattern-support", type=int, help="模式所需的不同已知概念对数（默认 2）")
    ap.add_argument("--min-confirmations", type=int, help="新关系所需的模式与原句匹配数（默认 2）")
    ap.add_argument("--rounds", type=int, default=3, help="关系学习的最大轮数 (默认 3)")
    ap.add_argument("--min-score", type=float, help="自举关系得分下限 [0,1]，默认不按得分截断")
    ap.add_argument("--dev-gold", help="开发集三元组 TSV，仅用于选择自举得分下限")
    ap.add_argument("--gold", help="评测用有向三元组 TSV，输出 evaluation.json")
    args = ap.parse_args(argv)
    if args.scope and not args.model:
        ap.error("--scope 需要 --model")
    if args.model and args.discover_patterns:
        ap.error("--discover-patterns 不运行关系分类")
    if not args.seeds and (args.min_pattern_support is not None or args.min_confirmations is not None):
        ap.error("--min-pattern-support 和 --min-confirmations 需配合 --seeds 使用")
    if args.dev_gold and (not args.seeds or args.gold or args.min_score is not None):
        ap.error("--dev-gold 需要 --seeds，且不能与 --gold 或 --min-score 同用")
    if args.min_score is not None and (not args.seeds or not 0 <= args.min_score <= 1):
        ap.error("--min-score 需配合 --seeds 使用，范围 [0,1]")
    if args.gold and args.discover_patterns:
        ap.error("--discover-patterns 不生成关系，无法评测")
    if args.max_sent_concepts is not None and args.max_sent_concepts < 1:
        ap.error("--max-sent-concepts 须为正整数")
    if args.min_npmi is not None and not -1 <= args.min_npmi <= 1:
        ap.error("--min-npmi 应在 [-1,1] 内")
    if args.rounds < 1:
        ap.error("--rounds 至少为 1")
    if args.discover_patterns and args.seeds:
        ap.error("--discover-patterns 只生成触发词表，请单独运行 --seeds")

    if not args.concepts and not args.model:
        ap.error("请提供 --concepts 或 --model")
    if args.model:
        from .supervised import Classifier
        try:
            classifier = Classifier.load(args.model)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            ap.error(f"无法加载关系模型：{exc}")
    concepts = load_concepts(args.concepts) if args.concepts else dict.fromkeys(classifier.types, 0)
    print("概念: %d 个" % len(concepts))

    seeds = set()
    if args.seeds:
        from .bootstrap import Support, bootstrap, load_seeds
        try:
            support = Support(
                pairs=Support.pairs if args.min_pattern_support is None else args.min_pattern_support,
                confirmations=Support.confirmations if args.min_confirmations is None else args.min_confirmations)
            seeds = load_seeds(args.seeds, concepts)
        except (OSError, ValueError) as exc:
            ap.error(str(exc))

    exts = tuple(e.strip() for e in args.exts.split(","))
    sentences = load_sentences(args.corpus, exts)
    matcher = Matcher(concepts)

    # 模式自举: 挖触发词候选后退出
    if args.discover_patterns:
        from .patterns import mine_triggers
        rows = mine_triggers(sentences, matcher, args.min_pairs, args.min_count)
        os.makedirs(args.out, exist_ok=True)
        p = os.path.join(args.out, "triggers_candidates.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write("触发词\t概念对数\t总次数\t例\n")
            for g, np_, nc, (l, r, ex) in rows:
                f.write("%s\t%d\t%d\t%s【%s】%s\n" % (g, np_, nc, l, g, r))
        print("候选触发词: %d 个 -> %s" % (len(rows), p))
        print("人工审一遍(删噪声行), 再用 --triggers 重跑抽边")
        return

    # ① 共现边(嵌套概念对自动归为"包含"边)
    df, cooc, evidence, n_sent = count_cooccurrence(
        sentences, matcher, max_sent_concepts=args.max_sent_concepts)
    cooc_edges, contain_edges = score_edges(cooc, df, n_sent, args.min_cooc, args.min_pmi, args.min_npmi)
    for e in cooc_edges + contain_edges:
        e["evidence"] = evidence.get(tuple(sorted((e["source"], e["target"]))), [])
    print("共现边: %d, 包含边: %d (概念命中 %d 个)" % (len(cooc_edges), len(contain_edges), len(df)))

    # ② Hearst 类型化边 (+ 审定触发词抽动词关系边)
    typed_edges = extract_all(sentences, matcher)
    if args.triggers:
        from .patterns import extract_trigger_edges, load_triggers
        trigs = load_triggers(args.triggers)
        trig_edges = extract_trigger_edges(sentences, matcher, trigs)
        typed_edges += trig_edges
        print("触发词关系边: %d (触发词 %d 个)" % (len(trig_edges), len(trigs)))
    if args.seeds:
        if args.dev_gold:
            from .bootstrap import calibrate
            from .evaluation import load_triples
            try:
                dev = load_triples(args.dev_gold)
                learned, report = calibrate(sentences, matcher, seeds, dev, args.rounds, support=support)
            except (OSError, ValueError) as exc:
                ap.error(str(exc))
            print("开发集选择的自举得分下限：", report["min_score"])
        else:
            learned, report = bootstrap(sentences, matcher, seeds, args.rounds,
                                        min_score=args.min_score or 0.0, support=support)
        # 已有抽取器的计数和证据保持不变，避免同一句重复计数。
        existing = {(e["source"], e["relation"], e["target"]): e for e in typed_edges}
        for edge in learned:
            key = edge["source"], edge["relation"], edge["target"]
            if key in existing:
                existing[key].update({k: edge[k] for k in ("patterns", "round", "score", "witnesses")})
            else:
                typed_edges.append(edge)
        print("自举学习: %d 轮，通过筛选 %d 条，待审 %d 条" %
              (len(report["rounds"]), len(learned), len(report["pending"])))
    if args.model:
        from .textutil import iter_files, read_text

        try:
            records = sentences if args.scope == "sentence" else (
                line for path in iter_files(args.corpus, exts)
                for line in (read_text(path) or "").splitlines() if line.strip())
            classified = classifier.extract(records, matcher)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            ap.error(f"无法使用关系模型：{exc}")
        existing = {(e["source"], e["relation"], e["target"]): e for e in typed_edges}
        for edge in classified:
            key = edge["source"], edge["relation"], edge["target"]
            if key in existing:
                existing[key]["margin"] = edge["margin"]
                if "probability" in edge:
                    existing[key]["probability"] = edge["probability"]
            else:
                typed_edges.append(edge)
        print(f"监督式关系：{len(classified)} 条")
    from collections import Counter
    by_rel = Counter(e["relation"] for e in typed_edges)
    print("类型化边: %d (%s)" % (len(typed_edges),
          ", ".join("%s:%d" % kv for kv in by_rel.most_common())))

    if args.gold:
        from .evaluation import evaluate, load_triples
        try:
            metrics = evaluate(typed_edges, load_triples(args.gold), seeds)
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
        print("类型化关系评测：精确率 {precision:.2%}，召回率 {recall:.2%}，F1 {f1:.2%}"
              .format(**metrics["micro"]))

    # ③ 概念属性抽取(键值对挂在概念节点上)
    from .attrs import extract_attributes
    attrs = extract_attributes(args.corpus, matcher, exts)
    n_attr = sum(len(v) for v in attrs.values())
    print("属性: %d 条, 覆盖概念 %d 个" % (n_attr, len(attrs)))

    # ④ 图组装: 类型化边全保留, 包含边取 top 150, 共现边补足 --top-edges
    typed_edges.sort(key=lambda e: -e["cooc"])
    viz_edges = (typed_edges + contain_edges[:150]
                 + cooc_edges[:args.top_edges])
    nodes = {}
    for e in viz_edges:
        for w in (e["source"], e["target"]):
            if w not in nodes:
                nodes[w] = {"id": w, "freq": concepts.get(w, 0), "df": df.get(w, 0)}
    node_list = sorted(nodes.values(), key=lambda n: -n["df"])

    # 可视化节点附带的属性(每概念最多 12 条)
    viz_attrs = {}
    for n in node_list:
        rows = attrs.get(n["id"])
        if rows:
            viz_attrs[n["id"]] = [{"k": r["attr"], "v": r["value"], "n": r["freq"]}
                                  for r in rows[:12]]

    os.makedirs(args.out, exist_ok=True)
    if args.model:
        with open(os.path.join(args.out, "classified.json"), "w", encoding="utf-8") as f:
            json.dump(classified, f, ensure_ascii=False, indent=1)
    if args.gold:
        with open(os.path.join(args.out, "evaluation.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
    if args.seeds:
        with open(os.path.join(args.out, "bootstrap.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
    p1 = os.path.join(args.out, "edges.json")
    with open(p1, "w", encoding="utf-8") as f:
        json.dump({"typed": typed_edges, "contain": contain_edges,
                   "cooccur": cooc_edges}, f, ensure_ascii=False, indent=1)
    p3 = os.path.join(args.out, "attributes.json")
    with open(p3, "w", encoding="utf-8") as f:
        json.dump(attrs, f, ensure_ascii=False, indent=1)
    p2 = os.path.join(args.out, "graph.html")
    render_html(p2, node_list, viz_edges, args.title, viz_attrs)
    print("产出:\n  %s\n  %s\n  %s" % (p1, p3, p2))
    print("图规模: %d 节点 / %d 边(可视化), 完整边见 edges.json" % (len(node_list), len(viz_edges)))


if __name__ == "__main__":
    main()

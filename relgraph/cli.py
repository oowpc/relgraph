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
    ap.add_argument("--concepts", required=True,
                    help="概念表(newwords 的 candidates.txt / ranked_multi.txt / dict.txt)")
    ap.add_argument("--corpus", required=True, help="语料目录或文件")
    ap.add_argument("--out", default="out_graph", help="输出目录(默认 ./out_graph)")
    ap.add_argument("--exts", default="md,txt", help="语料扩展名(默认 md,txt)")
    ap.add_argument("--min-cooc", type=int, default=5, help="共现边最小共现句数(默认 5)")
    ap.add_argument("--min-pmi", type=float, default=1.0, help="共现边最小 PMI(默认 1.0)")
    ap.add_argument("--max-sent-concepts", type=int, default=20,
                    help="单句概念数上限, 超出视为清单句不计共现对(默认 20)")
    ap.add_argument("--top-edges", type=int, default=400, help="可视化最大边数(默认 400)")
    ap.add_argument("--title", default="relgraph 概念图", help="图标题")
    ap.add_argument("--discover-patterns", action="store_true",
                    help="模式自举: 挖候选触发词表后退出(不出图)")
    ap.add_argument("--triggers", default="",
                    help="审定的触发词表(一行一词); 提供后按触发词抽动词关系边")
    ap.add_argument("--min-pairs", type=int, default=10, help="挖掘: 触发词最少连接的概念对数(默认 10)")
    ap.add_argument("--min-count", type=int, default=10, help="挖掘: 触发词最少出现次数(默认 10)")
    ap.add_argument("--version", action="version", version="relgraph " + __version__)
    args = ap.parse_args(argv)

    concepts = load_concepts(args.concepts)
    print("概念: %d 个" % len(concepts))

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
    cooc_edges, contain_edges = score_edges(cooc, df, n_sent, args.min_cooc, args.min_pmi)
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
    from collections import Counter
    by_rel = Counter(e["relation"] for e in typed_edges)
    print("类型化边: %d (%s)" % (len(typed_edges),
          ", ".join("%s:%d" % kv for kv in by_rel.most_common())))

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

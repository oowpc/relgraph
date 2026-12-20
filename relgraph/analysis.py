"""独立分析 relgraph 输出的 edges.json，不依赖可视化采样。"""
import argparse
import json
from pathlib import Path

from .graph import louvain, pagerank, participation, project, shortest_path, suggest

LAYERS = ("typed", "cooccur", "contain")


def analyze(data, layers=("typed", "cooccur"), path=None, limit=0, metric="adamic_adar"):
    if not isinstance(data, dict) or not layers:
        raise ValueError("需要 edges.json 和至少一个边类别")
    layers = list(dict.fromkeys(layers))
    for layer in layers:
        if layer not in LAYERS or not isinstance(data.get(layer), list):
            raise ValueError(f"无效或缺少边列表 {layer}")
    adj = project(edge for layer in layers for edge in data[layer])
    result = {"layers": layers, "node_count": len(adj),
              "edge_count": sum(map(len, adj.values())) // 2}
    if path is not None:
        result["path"] = dict(source=path[0], target=path[1], nodes=shortest_path(adj, *path))
    rank = pagerank(adj)
    groups, result["modularity"] = louvain(adj)
    bridge = participation(adj, groups)
    result["nodes"] = [dict(id=u, degree=len(adj[u]), pagerank=rank[u],
                            community=groups[u], participation=bridge[u])
                       for u in sorted(adj, key=lambda v: (-rank[v], v))]
    if limit:
        result["metric"] = metric
        result["suggestions"] = suggest(adj, limit, metric)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("edges", type=Path, help="抽取结果 edges.json")
    ap.add_argument("--layers", nargs="+", choices=LAYERS, default=["typed", "cooccur"])
    ap.add_argument("--path", nargs=2, metavar=("源", "目标"), help="查询最短路径")
    ap.add_argument("--suggest", type=int, default=0, help="返回前 K 对潜在关联，默认关闭")
    ap.add_argument("--metric", choices=["adamic_adar", "jaccard"], default="adamic_adar")
    ap.add_argument("--out", type=Path, help="分析报告 JSON 文件，默认输出到标准输出")
    args = ap.parse_args(argv)
    try:
        if args.out and args.out.exists() and args.out.samefile(args.edges):
            ap.error("不能覆盖输入的边文件")
        data = json.loads(args.edges.read_text(encoding="utf-8"))
        result = analyze(data, args.layers, args.path, args.suggest, args.metric)
        text = json.dumps(result, ensure_ascii=False, indent=2)
        if args.out:
            args.out.write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
    except (OSError, ValueError, RuntimeError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()

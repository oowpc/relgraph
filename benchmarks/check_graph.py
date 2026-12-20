"""Optional differential checks. Run with PYTHONPATH=. and NetworkX + SciPy."""
from math import isclose

import networkx as nx

from relgraph.graph import louvain, pagerank, shortest_path, suggest


def check(graph):
    g = nx.relabel_nodes(graph, str)
    adj = {n: frozenset(g[n]) for n in sorted(g)}
    ranks = pagerank(adj)
    ref = nx.pagerank(g, weight=None, tol=1e-12, max_iter=1000)
    assert all(abs(ref[k] - ranks[k]) < 1e-9 for k in adj)
    part, q = louvain(adj)
    communities = [{k for k in adj if part[k] == label} for label in set(part.values())]
    if g.number_of_edges():
        expected = nx.community.modularity(g, communities, weight=None)
        assert isclose(q, expected, abs_tol=1e-12)
        assert q >= -1e-12
    guesses = {(e["source"], e["target"]): e for e in suggest(adj, len(adj)**2)}
    for metric, calc in [("jaccard", nx.jaccard_coefficient),
                         ("adamic_adar", nx.adamic_adar_index)]:
        expected = {tuple(sorted((u, v))): x for u, v, x in calc(g) if x}
        assert guesses.keys() == expected.keys()
        assert all(isclose(x, guesses[pair][metric]) for pair, x in expected.items())
    for u, distances in nx.all_pairs_shortest_path_length(g):
        for v in g:
            path = shortest_path(adj, u, v)
            assert (len(path) - 1 if path else None) == distances.get(v)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("需要启用 Python 断言")
    graphs = nx.graph_atlas_g() + [nx.karate_club_graph()]
    graphs.extend(nx.gnp_random_graph(50, .08, seed=i) for i in range(10))
    for graph in graphs:
        check(graph)
    print(f"NetworkX {nx.__version__}: {len(graphs)} graphs OK")

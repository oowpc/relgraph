"""无向简单图分析。节点为字符串，邻接表由 project 构造。"""
from collections import Counter, defaultdict, deque
from heapq import nsmallest
from math import fsum, log


def project(edges):
    """忽略方向、多重边和自环，保留仅有自环的节点。"""
    adj = defaultdict(set)
    for edge in edges:
        if not isinstance(edge, dict):
            raise ValueError("每条边须为 JSON 对象")
        a, b = edge.get("source"), edge.get("target")
        if not all(isinstance(x, str) and x for x in (a, b)):
            raise ValueError("边的两端须为非空字符串")
        if a == b:
            adj.setdefault(a, set())
        else:
            adj[a].add(b)
            adj[b].add(a)
    return {u: frozenset(adj[u]) for u in sorted(adj)}


def pagerank(adj, alpha=0.85, tol=1e-10, max_iter=1000):
    """均匀跳转，孤点质量均匀重分配。按全图 L1 残差停止。"""
    if not (0 <= alpha < 1 and tol > 0 and max_iter > 0):
        raise ValueError("PageRank 参数无效")
    n = len(adj)
    if not n:
        return {}
    rank = dict.fromkeys(adj, 1 / n)
    for _ in range(max_iter):
        dangling = fsum(rank[u] for u in adj if not adj[u])
        base = (1 - alpha + alpha * dangling) / n
        new = {u: base + alpha * fsum(rank[v] / len(adj[v]) for v in adj[u])
               for u in adj}
        if fsum(abs(new[u] - rank[u]) for u in adj) <= tol:
            return new
        rank = new
    raise RuntimeError("PageRank 未在指定轮数内收敛")


def _local_moves(weights):
    # 双向存储边，压缩后的自环权重已计两次。令 M=2m，
    # 移除 u 后，插入 C 的模块度增益与 M*k(u,C)-k(u)*vol(C) 成正比。
    degree = {u: sum(row.values()) for u, row in weights.items()}
    volume = degree.copy()
    total = sum(degree.values())
    group = {u: u for u in weights}
    while True:
        changed = False
        for u, row in weights.items():
            old = group[u]
            links = Counter()
            for v, w in row.items():
                if u != v:
                    links[group[v]] += w
            volume[old] -= degree[u]

            def gain(c):
                return total * links[c] - degree[u] * volume[c]

            best = old
            for c in sorted(links):
                if gain(c) > gain(best):
                    best = c
            group[u] = best
            volume[best] += degree[u]
            changed |= best != old
        if not changed:
            return group


def louvain(adj):
    """确定性 Louvain，分辨率 1。返回节点所属社区和原图上的模块度。"""
    weights = {u: dict.fromkeys(adj[u], 1) for u in adj}
    membership = {u: u for u in adj}
    while weights:
        group = _local_moves(weights)
        if len(set(group.values())) == len(weights):
            break
        membership = {u: group[c] for u, c in membership.items()}
        reduced = {c: Counter() for c in sorted(set(group.values()))}
        for u, row in weights.items():
            for v, w in row.items():
                reduced[group[u]][group[v]] += w
        weights = reduced
    total = sum(map(len, adj.values()))
    if not total:
        return membership, 0.0
    modularity = fsum(row.get(c, 0) / total - (sum(row.values()) / total) ** 2
                      for c, row in weights.items())
    # 社区标签取原始成员的字典序最小值，与压缩过程中的临时标签解耦。
    names = {}
    for node in sorted(membership):
        names.setdefault(membership[node], node)
    return {u: names[c] for u, c in membership.items()}, modularity


def participation(adj, membership):
    """参与系数 1 - Σ(k_ic/k_i)^2，衡量邻接关系在社区间的分散程度。"""
    result = {}
    for u, neighbors in adj.items():
        counts = Counter(membership[v] for v in neighbors)
        result[u] = 1 - fsum((k / len(neighbors)) ** 2 for k in counts.values()) if neighbors else 0.0
    return result


def shortest_path(adj, source, target):
    """BFS，等长路径按字典序择一，不连通返回 None。"""
    for u in (source, target):
        if u not in adj:
            raise ValueError(f"图中没有节点 {u}")
    parent = {source: None}
    queue = deque([source])
    while queue:
        u = queue.popleft()
        if u == target:
            path = []
            while u is not None:
                path.append(u)
                u = parent[u]
            return path[::-1]
        for v in sorted(adj[u]):
            if v not in parent:
                parent[v] = u
                queue.append(v)
    return None


def _two_hop_pairs(adj):
    # 逐源枚举有共同邻居的非边，避免建立全图节点对矩阵。
    for u, neighbors in adj.items():
        common = defaultdict(list)
        for w in neighbors:
            for v in adj[w]:
                if u < v and v not in neighbors:
                    common[v].append(w)
        for v, shared in common.items():
            union_size = len(neighbors) + len(adj[v]) - len(shared)
            yield dict(source=u, target=v, common_neighbors=sorted(shared),
                       jaccard=len(shared) / union_size,
                       adamic_adar=fsum(1 / log(len(adj[w])) for w in shared))


def suggest(adj, limit, metric="adamic_adar"):
    """按指定指标选前 K 对，另一个指标不参与排序。"""
    if limit < 0 or metric not in {"adamic_adar", "jaccard"}:
        raise ValueError("候选数量或排序指标无效")
    return nsmallest(limit, _two_hop_pairs(adj),
                     key=lambda e: (-e[metric], e["source"], e["target"]))

from itertools import combinations
import networkx as nx
from networkx.algorithms.approximation import clique as approx_clique
from ortools.sat.python import cp_model
import _gc_ext


def _solve_cpsat(problem):
    n = len(problem)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            if problem[i][j]:
                G.add_edge(i, j)
    G.remove_edges_from(nx.selfloop_edges(G))

    dominator = {v: v for v in G.nodes()}
    G_red = G.copy()
    prev_size = -1
    while len(G_red.nodes()) != prev_size:
        prev_size = len(G_red.nodes())
        adj = {v: set(G_red.neighbors(v)) for v in G_red.nodes()}
        redundant = []
        for u, v in combinations(G_red.nodes(), 2):
            if adj[u] <= adj[v]:
                redundant.append(u)
                dominator[u] = v
            elif adj[v] <= adj[u]:
                redundant.append(v)
                dominator[v] = u
        G_red.remove_nodes_from(redundant)

    V = list(G_red.nodes())
    E = list(G_red.edges())
    ub = len(set(nx.greedy_color(G_red, strategy="DSATUR").values()))
    Q = sorted(approx_clique.max_clique(G_red))
    lb = len(Q)
    if lb == ub:
        g = nx.greedy_color(G_red, strategy="DSATUR")
        colors = [0] * n
        for v in range(n):
            r = v
            while dominator[r] != r:
                r = dominator[r]
            colors[v] = g[r] + 1
        return colors

    model = cp_model.CpModel()
    x = {(u, i): model.NewBoolVar(f"x_{u}_{i}") for u in V for i in range(ub)}
    w = [model.NewBoolVar(f"w_{i}") for i in range(ub)]
    for i, u in enumerate(Q):
        model.Add(x[(u, i)] == 1)
    for u in V:
        model.Add(sum(x[(u, i)] for i in range(ub)) == 1)
    for u, v in E:
        for i in range(ub):
            model.Add(x[(u, i)] + x[(v, i)] <= w[i])
    for i in range(ub):
        model.Add(w[i] <= sum(x[(u, i)] for u in V))
    for i in range(1, ub):
        model.Add(w[i - 1] >= w[i])
    model.Minimize(sum(w))
    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    if status != cp_model.OPTIMAL:
        return []
    c_red = {}
    for u in V:
        for i in range(ub):
            if solver.Value(x[(u, i)]) == 1:
                c_red[u] = i + 1
                break
    colors = [0] * n
    for v in range(n):
        r = v
        while dominator[r] != r:
            r = dominator[r]
        colors[v] = c_red[r]
    used = sorted(set(colors))
    remap = {old: new for new, old in enumerate(used, start=1)}
    return [remap[c] for c in colors]


class Solver:
    def solve(self, problem):
        res = _gc_ext.solve_coloring(problem)
        if res is not None:
            return res
        return _solve_cpsat(problem)

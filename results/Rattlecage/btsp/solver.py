import itertools
import networkx as nx
from pysat.solvers import Solver as SATSolver
import _btsp


def _fallback_solve(problem: list[list[float]]) -> list[int]:
    n = len(problem)
    if n <= 1:
        return [0, 0]
    G = nx.Graph()
    for i, j in itertools.combinations(range(n), 2):
        G.add_edge(i, j, weight=problem[i][j])
    edges_sorted = sorted(G.edges, key=lambda e: G.edges[e]["weight"])
    edge_vars = {e: idx for idx, e in enumerate(edges_sorted, start=1)}

    def get_var(u, v):
        return edge_vars[(u, v)] if (u, v) in edge_vars else edge_vars[(v, u)]

    sat = SATSolver("Minicard")
    all_vars = list(edge_vars.values())
    sat.add_atmost(all_vars, n)
    sat.add_atmost([-v for v in all_vars], len(all_vars) - n)
    for node in range(n):
        inc = [get_var(node, nb) for nb in G.neighbors(node)]
        sat.add_atmost(inc, 2)
        sat.add_atmost([-v for v in inc], len(inc) - 2)

    all_nodes = set(range(n))

    def find_hc(idx):
        assump = [-edge_vars[e] for e in edges_sorted[idx + 1 :]]
        while sat.solve(assumptions=assump):
            model = {v for v in sat.get_model() if v > 0}
            sol_edges = [e for e, var in edge_vars.items() if var in model]
            sg = G.edge_subgraph(sol_edges)
            comps = list(nx.connected_components(sg))
            if len(comps) == 1:
                return sol_edges
            for comp in comps:
                cset = set(comp)
                clause = [get_var(u, v) for u in cset for v in (all_nodes - cset) if G.has_edge(u, v)]
                sat.add_clause(clause)
        return None

    lo, hi = n - 1, len(edges_sorted) - 1
    best = None
    while lo < hi:
        mid = (lo + hi) // 2
        res = find_hc(mid)
        if res is None:
            lo = mid + 1
        else:
            best = res
            hi = max(edge_vars[e] - 1 for e in res)
    if best is None:
        best = find_hc(hi)
    tg = nx.Graph()
    for u, v in best:
        tg.add_edge(u, v)
    path = list(nx.dfs_preorder_nodes(tg, source=0))
    path.append(0)
    return path


class Solver:
    def solve(self, problem: list[list[float]]) -> list[int]:
        res = _btsp.solve_btsp(problem)
        if res is not None:
            return res
        return _fallback_solve(problem)

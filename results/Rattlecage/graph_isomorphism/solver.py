import networkx as nx
from _iso_ext import find_isomorphism


class Solver:
    def solve(self, problem):
        n = problem["num_nodes"]
        res = find_isomorphism(n, problem["edges_g1"], problem["edges_g2"])
        if res is not None:
            return {"mapping": res}
        G1 = nx.Graph()
        G2 = nx.Graph()
        G1.add_nodes_from(range(n))
        G2.add_nodes_from(range(n))
        G1.add_edges_from(problem["edges_g1"])
        G2.add_edges_from(problem["edges_g2"])
        gm = nx.algorithms.isomorphism.GraphMatcher(G1, G2)
        if not gm.is_isomorphic():
            return {"mapping": [-1] * n}
        iso_map = next(gm.isomorphisms_iter())
        return {"mapping": [iso_map[u] for u in range(n)]}

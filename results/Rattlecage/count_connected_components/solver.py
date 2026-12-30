import networkx as nx
from _cc_ext import count_cc


class Solver:
    def solve(self, problem):
        try:
            n = problem.get("num_nodes", 0)
            edges = problem["edges"]
            cc = count_cc(edges, n)
            if cc is not None:
                return {"number_connected_components": cc}
            G = nx.Graph()
            G.add_nodes_from(range(n))
            G.add_edges_from(edges)
            return {"number_connected_components": nx.number_connected_components(G)}
        except Exception:
            return {"number_connected_components": -1}

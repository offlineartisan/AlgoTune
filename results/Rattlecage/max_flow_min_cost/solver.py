import networkx as nx
import _fast_mcmf


class Solver:
    def solve(self, problem):
        res = _fast_mcmf.solve_mcmf(
            problem["capacity"], problem["cost"], int(problem["s"]), int(problem["t"])
        )
        if res is not None:
            return res
        cap = problem["capacity"]
        cost = problem["cost"]
        s, t = problem["s"], problem["t"]
        n = len(cap)
        G = nx.DiGraph()
        for i in range(n):
            G.add_node(i)
        for i in range(n):
            for j in range(n):
                if cap[i][j] > 0:
                    G.add_edge(i, j, capacity=cap[i][j], cost=cost[i][j])
        mf = nx.max_flow_min_cost(G, s, t)
        sol = [[0] * n for _ in range(n)]
        for i, d in mf.items():
            for j, v in d.items():
                sol[i][j] = v
        return sol

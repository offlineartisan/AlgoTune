import _dijkstra_ext


class Solver:
    def solve(self, problem):
        sources = problem["source_indices"]
        if not sources:
            return {"distances": []}
        n = problem["shape"][0]
        row = _dijkstra_ext.solve_dijkstra(
            problem["data"],
            problem["indices"],
            problem["indptr"],
            int(n),
            sources,
        )
        if row is None:
            return {"distances": []}
        return {"distances": [row]}

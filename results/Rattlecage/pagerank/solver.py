from typing import Any
from _pr_ext import compute_pagerank


class Solver:
    def solve(self, problem: dict[str, list[list[int]]], **kwargs) -> dict[str, list[float]]:
        return {"pagerank_scores": compute_pagerank(problem["adjacency_list"])}

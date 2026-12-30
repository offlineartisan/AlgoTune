from typing import Any
import numpy as np
import scipy.stats as stats
from scipy.stats import distributions
from _ks2samp_ext import ks_2samp_stat


class Solver:
    def solve(self, problem: dict[str, Any]) -> dict[str, Any]:
        s1 = problem["sample1"]
        s2 = problem["sample2"]
        res = ks_2samp_stat(s1, s2)
        if res is None:
            r = stats.ks_2samp(s1, s2, method="auto")
            return {"statistic": r.statistic, "pvalue": r.pvalue}
        d, n1, n2 = res
        if max(n1, n2) <= 10000:
            r = stats.ks_2samp(s1, s2, method="auto")
            return {"statistic": r.statistic, "pvalue": r.pvalue}
        en = (float(n1) * float(n2)) / float(n1 + n2)
        prob = float(distributions.kstwo.sf(d, round(en)))
        if prob < 0.0:
            prob = 0.0
        elif prob > 1.0:
            prob = 1.0
        return {"statistic": d, "pvalue": prob}

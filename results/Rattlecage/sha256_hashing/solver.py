import _sha256_ext


class Solver:
    def solve(self, problem):
        return {"digest": _sha256_ext.hash_bytes(problem["plaintext"])}

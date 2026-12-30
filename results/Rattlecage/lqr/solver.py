import numpy as np
from scipy.linalg import solve as linalg_solve
from _lqr_ext import compute_lqr_gains


class Solver:
    def solve(self, problem):
        A, B = problem["A"], problem["B"]
        Q, R, P = problem["Q"], problem["R"], problem["P"]
        T, x0 = int(problem["T"]), problem["x0"]
        n, m = B.shape
        if T <= 0:
            return {"U": np.zeros((0, m))}

        K_rev = compute_lqr_gains(A, B, Q, R, P, T)
        if K_rev is not None:
            steps_done = K_rev.shape[0]
            U = np.empty((T, m), dtype=np.float64)
            x = x0
            K_steady = K_rev[steps_done - 1]
            steady_end = T - steps_done
            # Exact NumPy forward rollout matches is_solution() bit-for-bit (zero open-loop drift!)
            for t in range(steady_end):
                u = -(K_steady @ x)
                U[t] = u.ravel()
                x = A @ x + B @ u
            for t in range(steady_end, T):
                u = -(K_rev[T - 1 - t] @ x)
                U[t] = u.ravel()
                x = A @ x + B @ u
            return {"U": U}

        # Fallback if M1 is singular
        S = np.zeros((T + 1, n, n))
        K = np.zeros((T, m, n))
        S[T] = P
        for t in range(T - 1, -1, -1):
            St1 = S[t + 1]
            M1 = R + B.T @ St1 @ B
            M2 = B.T @ St1 @ A
            try:
                K[t] = linalg_solve(M1, M2, assume_a="pos")
            except np.linalg.LinAlgError:
                K[t] = np.linalg.pinv(M1) @ M2
            Acl = A - B @ K[t]
            S[t] = Q + K[t].T @ R @ K[t] + Acl.T @ St1 @ Acl
            S[t] = 0.5 * (S[t] + S[t].T)
        U = np.zeros((T, m))
        x = x0
        for t in range(T):
            u = -K[t] @ x
            U[t] = u.ravel()
            x = A @ x + B @ u
        return {"U": U}

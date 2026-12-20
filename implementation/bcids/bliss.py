"""Toy BLISS (Bimodal Lattice Signature Scheme) for signing honeypot logs (Alg. 4).

Real BLISS works over the polynomial ring Z[x]/(x^n+1). This educational
version uses plain matrices but keeps BLISS's defining trick: a public matrix
A over Z_2q and a short secret S with A*S = q*I (mod 2q). Signing samples a
Gaussian y, hashes u = A*y (mod 2q) with the message into a sparse challenge
c, flips a random bit b and returns z = y + (-1)^b * S*c after rejection
sampling. Because A*(+-S*c) = q*c (mod 2q) for either sign, the verifier
recomputes u = A*z + q*c (mod 2q) without knowing b.

The parameters are far too small to be secure. They only show the mechanism.
"""
import hashlib

import numpy as np

Q = 12289  # the modulus BLISS uses


def _inv_mod_matrix(M: np.ndarray, q: int) -> np.ndarray:
    """Gauss-Jordan inverse of an integer matrix modulo a prime q."""
    n = M.shape[0]
    A = np.hstack([M % q, np.eye(n, dtype=np.int64)]).astype(np.int64)
    for col in range(n):
        pivot = next((r for r in range(col, n) if A[r, col] % q), None)
        if pivot is None:
            raise ValueError("singular")
        A[[col, pivot]] = A[[pivot, col]]
        A[col] = (A[col] * pow(int(A[col, col]), -1, q)) % q
        for r in range(n):
            if r != col and A[r, col]:
                A[r] = (A[r] - A[r, col] * A[col]) % q
    return A[:, n:]


class ToyBLISS:
    def __init__(self, n: int = 32, kappa: int = 8, sigma: float = 120.0, seed: int | None = None):
        self.n, self.m, self.kappa, self.sigma = n, 2 * n, kappa, sigma
        self.rng = np.random.default_rng(seed)
        self.keygen()

    def keygen(self) -> None:
        n, q, rng = self.n, Q, self.rng
        while True:
            S1 = rng.choice([-1, 0, 1], size=(n, n), p=[.25, .5, .25])
            S2 = np.eye(n, dtype=np.int64) + 2 * rng.choice([-1, 0, 1], size=(n, n), p=[.1, .8, .1])
            try:
                S2_inv = _inv_mod_matrix(S2, q)
                break
            except ValueError:
                continue
        A_bar = rng.integers(0, q, size=(n, n))
        B = (-(A_bar @ S1 % q) @ S2_inv) % q            # B*S2 = -A_bar*S1 (mod q)
        self.A = np.hstack([2 * A_bar, 2 * B + q * np.eye(n, dtype=np.int64)]) % (2 * q)
        self.S = np.vstack([S1, S2]).astype(np.int64)    # secret key
        assert np.array_equal(self.A @ self.S % (2 * q), q * np.eye(n, dtype=np.int64))
        # Rejection constant M = exp(max||Sc||^2 / 2 sigma^2) with a triangle-inequality bound.
        col_norm = np.linalg.norm(self.S, axis=0).max()
        self.max_sc = self.kappa * col_norm
        self.M = np.exp(self.max_sc ** 2 / (2 * self.sigma ** 2))
        self.bound_l2 = 2.0 * self.sigma * np.sqrt(self.m)

    @property
    def public_key(self) -> np.ndarray:
        return self.A

    def _challenge(self, u: np.ndarray, message: bytes) -> np.ndarray:
        """Hash (u mod 2q, message) to a 0/1 vector of weight kappa."""
        seed = hashlib.sha256(u.astype(np.int64).tobytes() + message).digest()
        idx, counter = [], 0
        while len(idx) < self.kappa:
            h = hashlib.sha256(seed + counter.to_bytes(4, "big")).digest()
            for i in range(0, 32, 2):
                j = int.from_bytes(h[i:i + 2], "big") % self.n
                if j not in idx and len(idx) < self.kappa:
                    idx.append(j)
            counter += 1
        c = np.zeros(self.n, dtype=np.int64)
        c[idx] = 1
        return c

    def sign(self, message: bytes) -> tuple[np.ndarray, np.ndarray, int]:
        """Return (z, c, attempts)."""
        q2 = 2 * Q
        for attempt in range(1, 1000):
            y = np.rint(self.rng.normal(0, self.sigma, self.m)).astype(np.int64)  # d ~ N(0, sigma^2 I)
            c = self._challenge(self.A @ y % q2, message)                          # F = H(A*d mod 2q, w)
            b = int(self.rng.integers(0, 2))                                       # random bit r_e
            sc = self.S @ c
            z = y + (-1) ** b * sc                                                 # S = d + (-1)^b K_c
            # Bimodal rejection sampling makes z independent of the secret.
            p = 1.0 / (self.M * np.exp(-sc @ sc / (2 * self.sigma ** 2)) * np.cosh(z @ sc / self.sigma ** 2))
            if self.rng.random() < min(p, 1.0):
                return z, c, attempt
        raise RuntimeError("rejection sampling did not terminate")

    def verify(self, message: bytes, z: np.ndarray, c: np.ndarray, A: np.ndarray | None = None) -> bool:
        A = self.A if A is None else A
        if np.linalg.norm(z) > self.bound_l2 or np.abs(z).max() >= Q // 2:
            return False
        u = (A @ z + Q * c) % (2 * Q)
        return np.array_equal(self._challenge(u, message), c)

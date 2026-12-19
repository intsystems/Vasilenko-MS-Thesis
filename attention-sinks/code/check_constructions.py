#!/usr/bin/env python3
"""Numerical checks of the explicit constructions and inequalities in the paper.

Build the paper's parameters and compare routing margins, outputs and costs
with the stated formulas. The block uses hard argmax routing from its scores
(or prescribed routing where noted), a value map, RMS normalization and a ReLU
MLP. Enumerate all role assignments for small contexts; sample with a fixed
seed for larger ones.

These float64 checks cover finite instances and do not replace the proofs.

Usage:
    python check_constructions.py

Requires numpy and scipy (see requirements.txt).
"""
import itertools
import sys

import numpy as np
from scipy.optimize import linprog

TOL = 1e-9
SEED = 0
RESULTS = []


def report(name, ok, detail):
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def nuc(m):
    return np.linalg.svd(m, compute_uv=False).sum()


def opnorm(m):
    return np.linalg.svd(m, compute_uv=False)[0]


def projector(generators):
    """Orthogonal projector onto the span of the given vectors (rows)."""
    q, r = np.linalg.qr(np.array(generators).T)
    q = q[:, np.abs(np.diag(r)) > 1e-10]
    return q @ q.T


# Model (Section 2)

class Model:
    """Embeddings for unit positions p_1..p_T that are orthogonal to the four
    auxiliary directions h_0, h_d, h_c, p_0."""

    def __init__(self, positions, extra_dims=0):
        positions = np.asarray(positions, dtype=float)
        self.T, m = positions.shape
        self.d = m + 4 + extra_dims
        eye = np.eye(self.d)
        self.h0, self.hd, self.hc, self.p0 = eye[0], eye[1], eye[2], eye[3]
        self.p = np.zeros((self.T + 1, self.d))          # p[t] for t = 1..T
        self.p[1:, 4:4 + m] = positions
        self.a = np.sqrt(self.d / 2)
        self.x0 = self.a * (self.h0 + self.p0)
        self.xD = self.a * (self.hd + self.p)            # row t: dormant embedding
        self.xC = self.a * (self.hc + self.p)            # row t: copy embedding

    def sequence(self, roles):
        rows = [self.x0] + [self.xD[t] if r == "D" else self.xC[t]
                            for t, r in enumerate(roles, start=1)]
        return np.array(rows)


def orthogonal_model(T, extra_dims=0):
    return Model(np.eye(T), extra_dims)


def polygon_model(T):
    theta = 2 * np.pi / T
    t = np.arange(1, T + 1)
    return Model(np.c_[np.cos(t * theta), np.sin(t * theta)])


def prescribed_index(pattern, roles, t):
    if roles[t - 1] == "C":
        return t - 1 if t >= 2 else 1     # predecessor; self at position one
    return 0 if pattern == "sink" else t  # BOS for a sink, self for a diagonal


def assignments(T, limit=1024, rng=None):
    """All role assignments if there are at most `limit`, else a fixed sample
    that always contains the all-dormant and all-copy sequences."""
    if 2 ** T <= limit:
        return list(itertools.product("DC", repeat=T))
    rng = rng or np.random.default_rng(SEED)
    sample = [tuple("D" * T), tuple("C" * T)]
    sample += [tuple(rng.choice(["D", "C"], size=T)) for _ in range(limit - 2)]
    return sample


def run_block(model, pattern, B, W1, W2, A=None, limit=1024):
    """Run the block on role assignments.

    With a score matrix A the attended index is the argmax of the actual causal
    scores; the returned margin is the smallest gap between the prescribed key
    and every other admissible key.  With A=None the routing is prescribed.
    Returns (max output error, min margin, number of sequences).
    """
    T, d = model.T, model.d
    max_err, min_margin = 0.0, np.inf
    seqs = assignments(T, limit)
    for roles in seqs:
        X = model.sequence(roles)
        S = X @ A @ X.T / np.sqrt(d) if A is not None else None
        for t in range(T + 1):
            want = 0 if t == 0 else prescribed_index(pattern, roles, t)
            chosen = want
            if S is not None and t > 0:
                scores = S[t, :t + 1]
                min_margin = min(min_margin, scores[want] - np.delete(scores, want).max())
                chosen = int(np.argmax(scores))
            r = X[t] + B @ X[chosen]
            z = np.sqrt(d) * r / np.linalg.norm(r)
            out = r + W2 @ np.maximum(W1 @ z, 0.0)
            if t == 0:
                target = X[0]
            elif roles[t - 1] == "D" or t == 1:
                target = 2 * X[t]
            else:
                target = X[t] + X[t - 1]
            max_err = max(max_err, np.abs(out - target).max())
    return max_err, min_margin, len(seqs)


# Constructions

def sink_construction(model, kappa):
    """Router (14), rank-T value projector (15) and MLP of Appendix A."""
    T, d, p = model.T, model.d, model.p
    A = np.outer(model.hd, model.h0 + model.p0) + np.outer(p[1], p[1])
    A += sum(np.outer(p[t], p[t - 1]) for t in range(2, T + 1))
    A *= 2 * kappa / np.sqrt(d)
    B = projector([model.hc - model.hd] + [model.hc + p[j] for j in range(1, T)])
    W1 = np.array([model.hd - model.hc] + [p[j] - model.hc for j in range(1, T + 1)])
    W2 = np.array([model.hd] + [p[j] for j in range(1, T + 1)]).T
    return A, B, W1, W2


def diagonal_construction(model, kappa):
    """Router and value projector of Appendix F; the MLP is zero."""
    T, d, p = model.T, model.d, model.p
    z = -T ** 2 / (T + 1)
    q = z * model.h0 + sum((z + 2 * k - 1) * p[k] for k in range(1, T + 1))
    A = np.outer(model.hd, q) + np.outer(p[1], p[1])
    A += sum(np.outer(p[u], p[u - 1]) for u in range(2, T + 1))
    A *= 2 * kappa / np.sqrt(d)
    B = projector([model.hd + p[j] for j in range(1, T + 1)]
                  + [model.hc + p[j] for j in range(1, T + 1)])
    return A, B, np.zeros((1, d)), np.zeros((d, 1)), q


def nonorthogonal_construction(model, kappa):
    """Dual-position construction of Appendix B."""
    T, d, p = model.T, model.d, model.p
    P = p[1:].T                                   # d x T
    G = P.T @ P
    dual = np.vstack([np.zeros(d), (P @ np.linalg.inv(G)).T])   # dual[t] for t = 1..T
    A = np.outer(model.hd, model.h0 + model.p0) + np.outer(dual[1], dual[1])
    A += sum(np.outer(dual[t], dual[t - 1]) for t in range(2, T + 1))
    A *= 2 * kappa / np.sqrt(d)
    B = projector([model.hd + p[i] for i in range(1, T + 1)]
                  + [model.hc + p[i] for i in range(1, T + 1)])
    W1 = np.array([model.hd - model.hc] + [dual[i] - model.hc for i in range(1, T + 1)])
    W2 = np.array([model.hd] + [p[i] for i in range(1, T + 1)]).T
    return A, B, W1, W2, G


def rank_r_output_construction(model):
    """Value projector and signed-pair MLP of Appendix C (routing prescribed)."""
    P = model.p[1:].T
    u, s, _ = np.linalg.svd(P, full_matrices=False)
    basis = u[:, s > 1e-10].T                     # orthonormal basis of the position space
    B = projector([model.hd, model.hc] + list(basis))
    W1 = np.array([model.hd - model.hc] + [b - 2 * model.hc for b in basis]
                  + [-b - 2 * model.hc for b in basis])
    W2 = np.array([model.hd] + list(basis) + [-b for b in basis]).T
    return B, W1, W2, len(basis)


def polygon_router(model, kappa):
    """Router of Section 6.1 for regular-polygon positions."""
    T, d = model.T, model.d
    theta = 2 * np.pi / T
    L = max(kappa / (1 - np.cos(theta)), kappa / np.cos(theta))
    c = (L + kappa) / 2
    u1, u2 = np.eye(d)[4], np.eye(d)[5]
    rot = (np.cos(theta) * (np.outer(u1, u1) + np.outer(u2, u2))
           + np.sin(theta) * (np.outer(u2, u1) - np.outer(u1, u2)))
    A = 2 / np.sqrt(d) * (L * rot + c * np.outer(model.hd, model.h0 + model.p0))
    return A, L, c


def balanced_mlp_cost(W1, W2):
    return 2 * np.linalg.norm(W1) * np.linalg.norm(W2)


# Checks

def check_orthogonal_sink(kappa=1.3):
    for T, extra in ((3, 0), (5, 0), (8, 0), (10, 0), (6, 5)):
        model = orthogonal_model(T, extra)
        d = model.d
        A, B, W1, W2 = sink_construction(model, kappa)
        err, margin, n = run_block(model, "sink", B, W1, W2, A)
        qk, vo, mlp = 2 * nuc(A), 2 * nuc(B), balanced_mlp_cost(W1, W2)
        qk_formula = 4 * kappa * (T - 2 + 2 * np.sqrt(2)) / np.sqrt(d)
        upper = qk_formula + 2 * T + 2 * np.sqrt(2) * (T + 1)
        lower = 2 * kappa * (T - 1) / np.sqrt(d) + (T - 1) / np.sqrt(2)
        ok = (err < TOL and margin > kappa - TOL and abs(qk - qk_formula) < TOL
              and abs(vo - 2 * T) < TOL and abs(mlp - 2 * np.sqrt(2) * (T + 1)) < TOL
              and np.linalg.norm(B @ model.x0) < TOL and lower <= qk + vo + mlp <= upper + TOL)
        report(f"orthogonal sink construction, T={T}, d={d}", ok,
               f"{n} assignments, output error {err:.1e}, margin {margin:.6f} (kappa={kappa}), "
               f"cost {qk + vo + mlp:.4f} = U_s {upper:.4f} >= L_s {lower:.4f}")


def check_sink_qk_certificate(kappa=1.3):
    for T in (3, 6, 12, 40):
        model = orthogonal_model(T)
        d, p = model.d, model.p
        A = sink_construction(model, kappa)[0]
        M = sum(np.outer(model.hc + p[t], p[t - 1] - p[t]) for t in range(2, T + 1))
        pairing = np.sum(A * M)
        ok = (opnorm(M) <= 2 + TOL and pairing >= 2 * kappa * (T - 1) / np.sqrt(d) - TOL
              and nuc(A) >= kappa * (T - 1) / np.sqrt(d) - TOL)
        report(f"sink QK certificate, T={T}", ok,
               f"||M||_op = {opnorm(M):.6f} <= 2, <A_s, M> = {pairing:.4f} >= "
               f"{2 * kappa * (T - 1) / np.sqrt(d):.4f}")


def check_orthogonal_diagonal(kappa=0.7):
    for T, extra in ((3, 0), (5, 0), (8, 0), (10, 0), (6, 5)):
        model = orthogonal_model(T, extra)
        d = model.d
        A, B, W1, W2, q = diagonal_construction(model, kappa)
        err, margin, n = run_block(model, "diagonal", B, W1, W2, A)
        R = np.sqrt(T * (T ** 3 + 4 * T ** 2 - T - 1) / (3 * (T + 1)))
        qk, vo = 2 * nuc(A), 2 * nuc(B)
        qk_lower = 2 * kappa / np.sqrt(d) * np.sqrt(2 * T * (T ** 2 - 1) / 3)
        qk_upper = 4 * kappa / np.sqrt(d) * (T + R)
        slack_lo = 4 * kappa / np.sqrt(d) * (R + T - 2)
        slack_hi = 4 * kappa / np.sqrt(d) * (R + T - 2 + np.sqrt(2))
        ok = (err < TOL and margin > kappa - TOL and abs(np.linalg.norm(q) - R) < TOL
              and qk_lower - TOL <= qk <= qk_upper + TOL and slack_lo - TOL <= qk <= slack_hi + TOL
              and abs(vo - 2 * (T + 1)) < TOL)
        report(f"orthogonal diagonal construction, T={T}, d={d}", ok,
               f"{n} assignments, output error {err:.1e}, margin {margin:.6f} (kappa={kappa}), "
               f"QK {qk_lower:.4f} <= {qk:.4f} <= {qk_upper:.4f}, VO {vo:.4f}")


def check_shift_lemma(trials=4000):
    """Lemma 3.1 on random instances and the exact family of Appendix E."""
    rng = np.random.default_rng(SEED)
    worst = 0.0
    for _ in range(trials):
        T, m = rng.integers(3, 13), rng.integers(1, 13)
        P = rng.standard_normal((m, T))
        P /= np.linalg.norm(P, axis=0)
        u = rng.standard_normal(m) * 10 ** rng.uniform(-2, 1.5)
        if rng.random() < 0.3:                    # shifts that nearly cancel one position
            u = -P[:, rng.integers(T)] * (1 + 10 ** rng.uniform(-6, -1) * rng.choice([-1, 1]))
        Y = (u[:, None] + P) / np.linalg.norm(u[:, None] + P, axis=0)
        H = np.eye(T) - np.ones((T, T)) / T
        worst = max(worst, opnorm(Y @ H) / opnorm(P))
    report("Lemma 3.1 on random positions and shifts", worst <= 2 + TOL,
           f"{trials} instances, largest ||YH||_op / ||P||_op = {worst:.4f} <= 2")

    max_dev = 0.0
    for T in (4, 16, 64):
        H = np.eye(T) - np.ones((T, T)) / T
        for rho in np.linspace(0, 0.999, 50):
            P = np.eye(T)
            u = -rho * P[:, 0]
            Y = (u[:, None] + P) / np.linalg.norm(u[:, None] + P, axis=0)
            s = np.sqrt(1 + rho ** 2)
            formula = np.sqrt(((T - 1) * (1 + rho / s) ** 2 + s ** -2) / T)
            max_dev = max(max_dev, abs(opnorm(Y @ H) - formula))
    L16 = np.sqrt((15 * (1 + 1 / np.sqrt(2)) ** 2 + 0.5) / 16)
    report("exact shift family, eq. (40)", max_dev < TOL and abs(L16 - 1.662325) < 5e-7,
           f"max deviation from the closed form {max_dev:.1e}, L_16 = {L16:.6f}")


def check_mlp_inequality(trials=2000):
    """Lemma 3.2 with hidden and output biases."""
    rng = np.random.default_rng(SEED + 1)
    worst = 0.0
    for _ in range(trials):
        d, T, width = rng.integers(2, 9), rng.integers(2, 9), rng.integers(1, 17)
        W1, W2 = rng.standard_normal((width, d)), rng.standard_normal((d, width))
        b1, b2 = rng.standard_normal((width, 1)), rng.standard_normal((d, 1))
        Z = rng.standard_normal((d, T)) * 10 ** rng.uniform(-1, 1)
        H = np.eye(T) - np.ones((T, T)) / T
        O = W2 @ np.maximum(W1 @ Z + b1, 0.0) + b2
        bound = 0.5 * (np.linalg.norm(W1) ** 2 + np.linalg.norm(W2) ** 2) * opnorm(Z @ H)
        worst = max(worst, nuc(O @ H) / bound)
    report("Lemma 3.2 on random two-layer ReLU networks", worst <= 1 + TOL,
           f"{trials} instances, largest ||OH||_* / (C_MLP ||ZH||_op / 2) = {worst:.4f} <= 1")


def check_nonorthogonal(kappa=1.1):
    rng = np.random.default_rng(SEED + 2)
    for T, eps in ((5, 0.3), (8, 0.15), (8, 0.6)):
        P = np.eye(T) + eps * rng.standard_normal((T, T))
        P /= np.linalg.norm(P, axis=0)
        model = Model(P.T)
        d = model.d
        A, B, W1, W2, G = nonorthogonal_construction(model, kappa)
        err, margin, n = run_block(model, "sink", B, W1, W2, A)
        mlp, vo, qk = balanced_mlp_cost(W1, W2), 2 * nuc(B), 2 * nuc(A)
        trace_inv, lam_min = np.trace(np.linalg.inv(G)), np.linalg.eigvalsh(G)[0]
        mlp_formula = 2 * np.sqrt((T + 1) * (T + 2 + trace_inv))
        qk_bound = 4 * kappa / np.sqrt(d) * (np.sqrt(2) + T / lam_min)
        delta = opnorm(G - np.eye(T))
        ok = (err < 1e-7 and margin > kappa - 1e-7 and abs(mlp - mlp_formula) < 1e-7
              and abs(vo - 2 * (T + 1)) < 1e-7 and qk <= qk_bound + 1e-7)
        report(f"nonorthogonal construction, T={T}, ||G - I||_op = {delta:.2f}", ok,
               f"{n} assignments, output error {err:.1e}, margin {margin:.6f}, "
               f"C_MLP {mlp:.4f}, C_QK {qk:.4f} <= {qk_bound:.4f}")


def check_rank_r_outputs():
    rng = np.random.default_rng(SEED + 3)
    for T, r in ((7, 1), (8, 2), (9, 3), (10, 5)):
        positions = rng.standard_normal((T, r))
        positions /= np.linalg.norm(positions, axis=1, keepdims=True)
        model = Model(positions)
        B, W1, W2, rank = rank_r_output_construction(model)
        err, _, n = run_block(model, "sink", B, W1, W2)
        cost = 2 * nuc(B) + balanced_mlp_cost(W1, W2)
        formula = 2 * (r + 2) + 2 * np.sqrt((2 + 10 * r) * (1 + 2 * r))
        ok = err < TOL and rank == r and abs(cost - formula) < TOL and formula <= 18 * r + TOL
        report(f"rank-r output construction (prescribed sink routing), T={T}, r={r}", ok,
               f"{n} assignments, output error {err:.1e}, C_VO + C_MLP = {cost:.4f} <= {18 * r}")


def check_polygon(kappa=1.0):
    for T, limit in ((5, 1024), (6, 1024), (9, 1024), (12, 4096), (60, 300), (300, 40)):
        model = polygon_model(T)
        d = model.d
        theta = 2 * np.pi / T
        A, L, c = polygon_router(model, kappa)
        B, W1, W2, rank = rank_r_output_construction(model)
        err, margin, n = run_block(model, "sink", B, W1, W2, A, limit=limit)
        qk, vo, mlp = 2 * nuc(A), 2 * nuc(B), balanced_mlp_cost(W1, W2)
        qk_formula = 4 / np.sqrt(d) * (2 * L + np.sqrt(2) * c)
        qk_lower = 2 * np.sqrt(2) * kappa / (np.sqrt(d) * (1 - np.cos(theta)))
        P = model.p[1:, 4:].T
        frame = (np.abs(P.sum(axis=1)).max() < 1e-9
                 and np.abs(P @ P.T - T / 2 * np.eye(2)).max() < 1e-9)
        ok = (err < 1e-7 * max(1.0, L) and margin > kappa - 1e-7 * max(1.0, L) and rank == 2
              and frame and abs(qk - qk_formula) < 1e-7 * qk and qk_lower <= qk
              and abs(vo - 8) < TOL and mlp <= 2 * np.sqrt(110) + TOL)
        report(f"polygon sink construction, T={T}, d={d}", ok,
               f"{n} assignments, output error {err:.1e}, margin {margin:.6f}, "
               f"C_QK {qk:.3f} (lower bound {qk_lower:.3f}), C_VO {vo:.1f}, C_MLP {mlp:.4f}")


def routing_constraints(model, pattern):
    """(query, winner, loser) triples required by hard routing with a margin."""
    T = model.T

    def both(k):
        return [model.xD[k], model.xC[k]]

    triples = []
    for t in range(1, T + 1):
        earlier = [key for k in range(1, t) for key in both(k)]
        query = model.xD[t]
        if pattern == "sink":
            winner, losers = model.x0, earlier + [query]
        else:
            winner, losers = query, earlier + [model.x0]
        triples += [(query, winner, loser) for loser in losers]
    for t in range(2, T + 1):
        query = model.xC[t]
        earlier = [key for k in range(1, t - 1) for key in both(k)]
        for winner in both(t - 1):
            triples += [(query, winner, loser) for loser in earlier + [query, model.x0]]
    triples.append((model.xC[1], model.xC[1], model.x0))
    return triples


def routing_feasible(model, pattern, kappa=1.0):
    """Test feasibility of the margin constraints with a linear program."""
    rows = np.array([np.outer(q, w - l).ravel() for q, w, l in routing_constraints(model, pattern)])
    res = linprog(np.zeros(rows.shape[1]), A_ub=-rows,
                  b_ub=-kappa * np.sqrt(model.d) * np.ones(len(rows)),
                  bounds=[(None, None)] * rows.shape[1], method="highs")
    return res.status == 0


def check_polygon_diagonal_infeasible():
    lengths = range(5, 13)
    sink = [routing_feasible(polygon_model(T), "sink") for T in lengths]
    diag = [routing_feasible(polygon_model(T), "diagonal") for T in lengths]
    report("Proposition 6.4: routing feasibility on the polygon, T=5..12",
           all(sink) and not any(diag),
           f"sink feasible for all lengths: {all(sink)}; diagonal feasible for some length: {any(diag)}")
    ortho = [routing_feasible(orthogonal_model(T), pattern)
             for T in (3, 5) for pattern in ("sink", "diagonal")]
    report("routing feasibility in the orthogonal model (control)", all(ortho),
           "sink and diagonal feasible for T=3, 5")
    worst = 0.0
    for T in lengths:
        p = polygon_model(T).p
        theta = 2 * np.pi / T
        worst = max(worst, np.abs((p[2] - p[1]) + (p[T] - p[T - 1])
                                  - 2 * np.cos(theta) * (p[1] - p[T])).max())
    report("polygon edge identity e_2 + e_T = 2 cos(theta) e_1", worst < TOL,
           f"max deviation {worst:.1e}")


def check_thresholds():
    """Sign changes and limits used in Proposition H.2 and eq. (52)."""
    def D(T):
        return np.sqrt(2 * T * (T ** 2 - 1) / 3)

    def R(T):
        return np.sqrt(T * (T ** 3 + 4 * T ** 2 - T - 1) / (3 * (T + 1)))

    def den(T):                       # denominator of kappa_**(T), eq. (51)
        return D(T) - 2 * (T + np.sqrt(2))

    def den_sharp(T):                 # denominator in eq. (52)
        return D(T) - 2 * (T - 2 + 2 * np.sqrt(2))

    def k1(T):                        # kappa_*(T), eq. (50)
        return np.sqrt(2) * (T + 1) * np.sqrt(T + 4) / (2 * (R(T) - np.sqrt(2)))

    def k2(T):                        # kappa_**(T), eq. (51)
        return ((T + 2) + np.sqrt(2) * (T + 1)) * np.sqrt(T + 4) / den(T)

    signs = den(8) < 0 < den(9) and den_sharp(7) < 0 < den_sharp(8)
    big = 1e8
    limits = (abs(k1(big) - np.sqrt(6) / 2) < 1e-3
              and abs(k2(big) - (1 + np.sqrt(2)) * np.sqrt(6) / 2) < 1e-3)
    implied = True
    for T in range(9, 400):
        kappa, d = 1.001 * k2(T), T + 4
        upper_full = 4 * kappa / np.sqrt(d) * (T + np.sqrt(2)) + 2 * (d - 2) + 2 * np.sqrt(2) * (T + 1)
        implied &= upper_full < 2 * kappa * D(T) / np.sqrt(d)
    report("finite-context thresholds (Proposition H.2, eq. (52))", signs and limits and implied,
           f"denominator signs at T=7,8,9 as stated: {signs}; limits {k1(big):.4f}, {k2(big):.4f}; "
           f"kappa > kappa_**(T) gives U_s0 < L_d for T=9..399: {implied}")


def check_figure_numbers():
    T, kappa = 128, 4.0
    d = T + 4
    sink = (4 * kappa * (T - 2 + 2 * np.sqrt(2)) / np.sqrt(d) + 2 * T + 2 * np.sqrt(2) * (T + 1))
    diag = 2 * kappa / np.sqrt(d) * np.sqrt(2 * T * (T ** 2 - 1) / 3)
    report("numbers printed in Figure 1(c)", f"{sink:.1f}" == "800.3" and f"{diag:.1f}" == "823.3",
           f"sink construction {sink:.1f}, diagonal QK lower bound {diag:.1f}")


def main():
    np.set_printoptions(precision=6, suppress=True)
    check_orthogonal_sink()
    check_sink_qk_certificate()
    check_orthogonal_diagonal()
    check_shift_lemma()
    check_mlp_inequality()
    check_nonorthogonal()
    check_rank_r_outputs()
    check_polygon()
    check_polygon_diagonal_infeasible()
    check_thresholds()
    check_figure_numbers()
    print(f"\n{sum(RESULTS)} of {len(RESULTS)} checks passed")
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())

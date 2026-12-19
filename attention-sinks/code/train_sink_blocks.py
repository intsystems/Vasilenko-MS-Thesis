#!/usr/bin/env python3
"""Train sink blocks with prescribed routing (Section 7, Figure 4).

Routing is fixed: dormant -> BOS, copy -> predecessor, first-position copy ->
self. Train W_V, W_O, W_1, W_2 on random role assignments in the orthogonal
model with d = T + 4:

    r = x + W_O W_V x_key,   z = sqrt(d) r / ||r||,   y = r + W_2 relu(W_1 z).

The loss is mean squared output error over the sampled batch, all T + 1
positions and d coordinates, plus lam * (C_VO + C_MLP), where
C_VO = ||W_V||_F^2 + ||W_O||_F^2 and C_MLP = ||W_1||_F^2 + ||W_2||_F^2.

Under prescribed routing, each output depends only on the token's position,
role and, for a copy token, its predecessor's role. A batch has at most 3T
distinct token cases, weighted by their counts. This gives the same loss and
stochastic gradient as evaluating every sequence (see --self-test).

Usage:
    python train_sink_blocks.py                       # all paper runs
    python train_sink_blocks.py --lengths 4 --seeds 0  # a single run
    python train_sink_blocks.py --self-test            # consistency checks

Requires numpy.
"""
import argparse
import csv
import itertools
import os

import numpy as np

FIELDS = ["T", "d", "width", "seed", "steps", "c_mlp", "c_mlp_balanced", "c_vo",
          "population_mse", "rel_err_dormant", "centered_err_nuclear", "centered_err_frobenius",
          "bos_value_norm", "lower_bound_exact", "bound_theorem_3_3", "bound_eq_17",
          "construction"]


# Task

class Task:
    """Distinct tokens of the bigram-backcopy task under sink routing."""

    def __init__(self, T):
        self.T, self.d = T, T + 4
        d, a = self.d, np.sqrt((T + 4) / 2)
        eye = np.eye(d)
        h0, hd, hc, p0 = eye[0], eye[1], eye[2], eye[3]
        pos = eye[4:]                                   # pos[t - 1] = p_t
        self.a = a
        self.x0 = a * (h0 + p0)
        self.xD = a * (hd + pos)                        # row t - 1: dormant token at position t
        self.xC = a * (hc + pos)                        # row t - 1: copy token at position t

        tokens, keys, targets, prob = [self.x0], [self.x0], [self.x0], [1.0]
        for t in range(1, T + 1):                       # dormant token attends BOS
            tokens.append(self.xD[t - 1]); keys.append(self.x0)
            targets.append(2 * self.xD[t - 1]); prob.append(0.5)
        tokens.append(self.xC[0]); keys.append(self.xC[0])   # first-position copy attends itself
        targets.append(2 * self.xC[0]); prob.append(0.5)
        for t in range(2, T + 1):                       # copy token attends its predecessor
            for prev in (self.xD[t - 2], self.xC[t - 2]):
                tokens.append(self.xC[t - 1]); keys.append(prev)
                targets.append(self.xC[t - 1] + prev); prob.append(0.25)
        self.X, self.K, self.Y = np.array(tokens), np.array(keys), np.array(targets)
        self.population_weights = np.array(prob) / (T + 1)

    def sample_roles(self, rng, batch):
        """Independent fair roles; True = copy, False = dormant."""
        return rng.integers(0, 2, size=(batch, self.T)).astype(bool)

    def token_shares(self, copy):
        """Share of each distinct token among all tokens of the given role assignments."""
        batch, T = copy.shape
        counts = [batch]                                           # BOS
        counts += list((~copy).sum(axis=0))                        # dormant at t = 1..T
        counts.append(copy[:, 0].sum())                            # copy at t = 1
        for t in range(2, T + 1):
            counts.append((copy[:, t - 1] & ~copy[:, t - 2]).sum())   # dormant predecessor
            counts.append((copy[:, t - 1] & copy[:, t - 2]).sum())    # copy predecessor
        return np.array(counts, dtype=float) / (batch * (T + 1))


# Model

def init_params(rng, d, width):
    """Uniform(-1/sqrt(fan_in), 1/sqrt(fan_in)) for every matrix."""
    def uniform(rows, cols):
        bound = 1 / np.sqrt(cols)
        return rng.uniform(-bound, bound, size=(rows, cols))
    return {"WV": uniform(d, d), "WO": uniform(d, d), "W1": uniform(width, d), "W2": uniform(d, width)}


def forward(params, X, K):
    """Block outputs for query tokens X (rows) attending to key tokens K (rows)."""
    d = X.shape[1]
    V = K @ params["WV"].T
    R = X + V @ params["WO"].T
    norm = np.linalg.norm(R, axis=1, keepdims=True)
    Z = np.sqrt(d) * R / norm
    P = Z @ params["W1"].T
    A = np.maximum(P, 0.0)
    out = R + A @ params["W2"].T
    return out, (V, R, norm, Z, P, A)


def penalty(params):
    return sum(np.sum(w ** 2) for w in params.values())


def loss_and_grads(params, X, K, Y, weights, lam):
    """Weighted mean squared error plus lam * (C_VO + C_MLP), with gradients."""
    d = X.shape[1]
    out, (V, R, norm, Z, P, A) = forward(params, X, K)
    err = out - Y
    mse = np.sum(weights[:, None] * err ** 2) / d
    d_out = 2 * weights[:, None] * err / d
    grads = {"W2": d_out.T @ A}
    d_P = (d_out @ params["W2"]) * (P > 0)
    grads["W1"] = d_P.T @ Z
    d_Z = d_P @ params["W1"]
    unit = Z / np.sqrt(d)
    d_R = d_out + np.sqrt(d) / norm * (d_Z - unit * np.sum(unit * d_Z, axis=1, keepdims=True))
    grads["WO"] = d_R.T @ V
    grads["WV"] = (d_R @ params["WO"]).T @ K
    for name in grads:
        grads[name] += 2 * lam * params[name]
    return mse + lam * penalty(params), mse, grads


def train(T, seed, steps=20000, batch=256, lr=3e-3, lam=1e-4, width=None):
    """Adam (beta = 0.9, 0.999, eps = 1e-8) with a cosine learning-rate schedule.

    One generator, seeded with `seed`, draws the initialization and then the batches.
    """
    task = Task(T)
    width = width or 4 * (T + 1)
    rng = np.random.default_rng(seed)
    params = init_params(rng, task.d, width)
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    b1, b2, eps = 0.9, 0.999, 1e-8
    for step in range(steps):
        weights = task.token_shares(task.sample_roles(rng, batch))
        _, _, grads = loss_and_grads(params, task.X, task.K, task.Y, weights, lam)
        rate = lr * 0.5 * (1 + np.cos(np.pi * step / steps))
        for k in params:
            m[k] = b1 * m[k] + (1 - b1) * grads[k]
            v[k] = b2 * v[k] + (1 - b2) * grads[k] ** 2
            m_hat, v_hat = m[k] / (1 - b1 ** (step + 1)), v[k] / (1 - b2 ** (step + 1))
            params[k] -= rate * m_hat / (np.sqrt(v_hat) + eps)
    return task, params


# Evaluation

def evaluate(task, params):
    """Costs, errors and bounds of a trained block.

    population_mse is the exact expectation of the training loss (without the
    penalty) over role assignments.  The output error E = [y_t - 2 x_t] is
    taken on the all-dormant sequence; EH is E with centered columns.
    """
    T, d, a = task.T, task.d, task.a
    out, _ = forward(params, task.X, task.K)
    population_mse = np.sum(task.population_weights[:, None] * (out - task.Y) ** 2) / d

    dormant_out, _ = forward(params, task.xD, np.tile(task.x0, (T, 1)))
    E = (dormant_out - 2 * task.xD).T                    # d x T
    EH = E - E.mean(axis=1, keepdims=True)
    nuclear = np.linalg.norm(EH, "nuc")
    frobenius = np.linalg.norm(EH)
    return {
        "c_mlp": np.sum(params["W1"] ** 2) + np.sum(params["W2"] ** 2),
        "c_mlp_balanced": 2 * np.linalg.norm(params["W1"]) * np.linalg.norm(params["W2"]),
        "c_vo": np.sum(params["WV"] ** 2) + np.sum(params["WO"] ** 2),
        "population_mse": population_mse,
        "rel_err_dormant": np.linalg.norm(E) / np.linalg.norm(2 * task.xD),
        "centered_err_nuclear": nuclear,                 # ||EH||_*
        "centered_err_frobenius": frobenius,             # ||EH||_F
        "bos_value_norm": np.linalg.norm(params["WO"] @ params["WV"] @ task.x0),
        # Corollary 3.4 (exact outputs); the maximum is its first term for T >= 4.
        "lower_bound_exact": max((T - 1) / np.sqrt(2), np.sqrt(2) * (T - 1) / np.sqrt(T)),
        # Theorem 3.3, eq. (7), with ||PH||_* = T - 1 and K_P = 1 for orthonormal positions.
        "bound_theorem_3_3": max(a * (T - 1) - nuclear, 0.0) / np.sqrt(d),
        # Eq. (17), the weaker Frobenius form of the same bound.
        "bound_eq_17": max((T - 1) / np.sqrt(2) - np.sqrt((T - 1) / d) * frobenius, 0.0),
        # MLP cost of the explicit construction of Theorem 4.1.
        "construction": 2 * np.sqrt(2) * (T + 1),
    }


def summarize(rows):
    """Per-length statistics over seeds (std is the sample standard deviation)."""
    print("\nSummary over seeds (std = sample standard deviation)")
    print("   T  runs  C_MLP mean    std  construction  cheaper by  max rel.err  Theorem 3.3 bound holds")
    lengths = sorted({row["T"] for row in rows})
    means = []
    for T in lengths:
        group = [row for row in rows if row["T"] == T]
        cost = np.array([row["c_mlp"] for row in group])
        std = cost.std(ddof=1) if len(cost) > 1 else float("nan")
        construction = group[0]["construction"]
        holds = sum(row["c_mlp"] >= row["bound_theorem_3_3"] for row in group)
        means.append(cost.mean())
        print(f"{T:4d}  {len(group):4d}  {cost.mean():10.3f}  {std:5.3f}  {construction:12.3f}  "
              f"{100 * (1 - cost.mean() / construction):9.1f}%  "
              f"{max(row['rel_err_dormant'] for row in group):11.2e}  {holds} of {len(group)}")
    if len(lengths) >= 3:
        slope, intercept = np.polyfit(lengths, means, 1)
        residual = np.max(np.abs(np.array(means) - (intercept + slope * np.array(lengths))))
        print(f"least-squares line through the means: {intercept:.3f} + {slope:.4f} T, "
              f"largest residual {residual:.3f}")


# Consistency checks

def direct_batch_mse(task, params, copy):
    """Mean squared error computed token by token on explicit sequences."""
    T = task.T
    total = 0.0
    for roles in copy:
        seq = [task.x0] + [task.xC[t] if roles[t] else task.xD[t] for t in range(T)]
        for t in range(T + 1):
            if t == 0:
                key, target = 0, seq[0]                 # BOS attends itself
            elif not roles[t - 1]:
                key, target = 0, 2 * seq[t]             # dormant attends BOS
            elif t == 1:
                key, target = 1, 2 * seq[1]             # first-position copy attends itself
            else:
                key, target = t - 1, seq[t] + seq[t - 1]   # copy attends its predecessor
            out, _ = forward(params, seq[t][None], seq[key][None])
            total += np.sum((out[0] - target) ** 2)
    return total / (len(copy) * (T + 1) * task.d)


def self_test(seed=0, lam=1e-4, h=1e-6):
    rng = np.random.default_rng(seed)
    ok = True

    # 1. Analytic gradients against central finite differences.
    task = Task(4)
    params = init_params(rng, task.d, 4 * (task.T + 1))
    weights = task.token_shares(task.sample_roles(rng, 256))
    _, _, grads = loss_and_grads(params, task.X, task.K, task.Y, weights, lam)
    worst = 0.0
    for name, w in params.items():
        for _ in range(25):
            i, j = rng.integers(w.shape[0]), rng.integers(w.shape[1])
            old = w[i, j]
            w[i, j] = old + h
            up = loss_and_grads(params, task.X, task.K, task.Y, weights, lam)[0]
            w[i, j] = old - h
            down = loss_and_grads(params, task.X, task.K, task.Y, weights, lam)[0]
            w[i, j] = old
            numeric = (up - down) / (2 * h)
            worst = max(worst, abs(numeric - grads[name][i, j]) / max(1e-12, abs(numeric)))
    print(f"gradients: largest relative error over 100 random entries = {worst:.2e}")
    ok &= worst < 1e-5

    # 2. The weighted loss on distinct tokens equals the loss over explicit sequences.
    worst = 0.0
    for T in (3, 5, 8):
        task = Task(T)
        params = init_params(rng, task.d, 4 * (T + 1))
        copy = task.sample_roles(rng, 64)
        weights = task.token_shares(copy)
        _, mse, _ = loss_and_grads(params, task.X, task.K, task.Y, weights, lam)
        worst = max(worst, abs(mse - direct_batch_mse(task, params, copy)) / mse)
    print(f"batch loss: largest relative difference from explicit sequences = {worst:.2e}")
    ok &= worst < 1e-12

    # 3. Population weights equal the token shares over all 2^T role assignments.
    task = Task(6)
    every = np.array(list(itertools.product([False, True], repeat=task.T)))
    worst = np.max(np.abs(task.token_shares(every) - task.population_weights))
    print(f"population weights: largest difference from full enumeration = {worst:.2e}")
    ok &= worst < 1e-15

    print("self-test passed" if ok else "self-test FAILED")
    return bool(ok)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--lengths", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--penalty", type=float, default=1e-4)
    parser.add_argument("--out", default="results/trained_sink_blocks.csv")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        raise SystemExit(0 if self_test() else 1)

    rows = []
    for T in args.lengths:
        for seed in args.seeds:
            task, params = train(T, seed, args.steps, args.batch, args.lr, args.penalty)
            stats = evaluate(task, params)
            row = {"T": T, "d": task.d, "width": 4 * (T + 1), "seed": seed, "steps": args.steps}
            row.update(stats)
            rows.append(row)
            print(f"T={T:3d} seed={seed}  C_MLP={stats['c_mlp']:8.3f}  C_VO={stats['c_vo']:8.3f}  "
                  f"mse={stats['population_mse']:.2e}  rel.err(dormant)={stats['rel_err_dormant']:.2e}  "
                  f"Theorem 3.3 bound={stats['bound_theorem_3_3']:7.3f}  "
                  f"holds={stats['c_mlp'] >= stats['bound_theorem_3_3']}", flush=True)
    summarize(rows)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{row[k]:.10g}" if isinstance(row[k], float) else row[k])
                             for k in FIELDS})
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()

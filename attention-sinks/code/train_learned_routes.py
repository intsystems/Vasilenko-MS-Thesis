"""Learn one-head BOS/predecessor/self softmax routing on the Section 7 task.

Example (from this directory; single-thread BLAS per process):
  OPENBLAS_NUM_THREADS=1 python train_learned_routes.py --jobs 4

Each (length, seed, penalty) arm starts from scratch. We optimize the exact
population objective. With a single block and three candidate keys, all role
sequences reduce exactly to the current and previous roles at each position.
"""
import argparse
import csv
import gzip
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from train_sink_blocks import Task, init_params


THRESHOLDS = (1e-2, 1e-3, 1e-4)
NAMES = ("WQ", "WK", "WV", "WO", "W1", "W2")


class ThreeKeyTask:
    def __init__(self, T):
        if T < 2:
            raise ValueError("Routing metrics require at least two context positions")
        task = Task(T)
        self.T, self.d = T, task.d
        self.emb = np.vstack([task.x0, task.xD, task.xC])
        # IDs are 0 for BOS, 1..T for dormant, T+1..2T for copy.
        # Key slots: BOS, predecessor, self. The invalid predecessor at t=1
        # and both redundant keys for the BOS query have zero probability.
        rows = [(0, 0, -1, (0, 0, 0), (True, False, False), task.x0, 1.)]
        for t in range(1, T + 1):
            for role in (0, 1):
                q = t + role * T
                for prev_role in ((0,) if t == 1 else (0, 1)):
                    prev = 0 if t == 1 else (t - 1 + prev_role * T)
                    target = self.emb[q] + self.emb[prev if t > 1 and role == 1 else q]
                    rows.append((q, t, role, (0, prev, q), (True, t > 1, True),
                                 target, 0.5 if t == 1 else 0.25))
        qids, self.position, self.role, keys, mask, target, weights = map(np.array, zip(*rows))
        self.qids, self.keys, self.mask, self.target = qids, keys, mask, target
        self.weights = weights / (T + 1)
        self.X = self.emb[qids]
        self.n = len(qids)
        self.ntok = len(self.emb)
        self.row_keys = np.arange(self.n)[:, None] * self.ntok + keys
        self.q_keys = qids[:, None] * self.ntok + keys
        self.dormant = (self.role == 0) & (self.position > 1)
        self.copy = (self.role == 1) & (self.position > 1)

    def scatter(self, indices, weights, nrows):
        out = np.bincount(indices.ravel(), weights=weights.ravel(), minlength=nrows * self.ntok)
        return out.reshape(nrows, self.ntok)


def initialize(task, seed):
    rng = np.random.default_rng(seed)
    scale = 1 / np.sqrt(task.d)
    params = {name: rng.uniform(-scale, scale, (task.d, task.d)) for name in ("WQ", "WK")}
    params.update(init_params(rng, task.d, 4 * (task.T + 1)))
    return params


def forward(task, p):
    E = task.emb
    Q, K, V = E @ p["WQ"].T, E @ p["WK"].T, E @ p["WV"].T
    scores = (Q @ K.T)[task.qids[:, None], task.keys] / np.sqrt(task.d)
    scores[~task.mask] = -np.inf
    probs = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    attention = task.scatter(task.row_keys, probs, task.n)
    transformed = V @ p["WO"].T
    residual = task.X + attention @ transformed
    length = np.linalg.norm(residual, axis=1, keepdims=True)
    z = np.sqrt(task.d) * residual / length
    hidden = np.maximum(z @ p["W1"].T, 0.)
    error = residual + hidden @ p["W2"].T - task.target
    row_mse = np.mean(error ** 2, axis=1)
    return (row_mse @ task.weights, row_mse, scores, probs, error, Q, K, V,
            attention, transformed, residual, length, z, hidden)


def gradients(task, p, state, lam):
    _, _, _, probs, error, Q, K, V, attention, transformed, residual, length, z, hidden = state
    dout = (2 / task.d) * task.weights[:, None] * error
    dh = (dout @ p["W2"]) * (hidden > 0)
    dz = dh @ p["W1"]
    unit = residual / length
    dr = dout + np.sqrt(task.d) / length * (dz - unit * (dz * unit).sum(axis=1, keepdims=True))
    dvout = attention.T @ dr
    dpi = np.take_along_axis(dr @ transformed.T, task.keys, axis=1)
    dlogits = probs * (dpi - (dpi * probs).sum(axis=1, keepdims=True))
    ds = task.scatter(task.q_keys, dlogits, task.ntok) / np.sqrt(task.d)
    g = {"WQ": (ds @ K).T @ task.emb, "WK": (ds.T @ Q).T @ task.emb,
         "WV": (dvout @ p["WO"]).T @ task.emb, "WO": dvout.T @ V,
         "W1": dh.T @ z, "W2": dout.T @ hidden}
    for name in NAMES:
        g[name] += 2 * lam * p[name]
    return g


def measure(task, p, state):
    mse, row_mse, scores, probs = state[:4]
    dormant, copy = task.dormant, task.copy
    winners = scores.argmax(axis=1)
    norm2 = {k: np.sum(v ** 2) for k, v in p.items()}
    return {
        "mse": mse,
        "dormant_mse": np.average(row_mse[task.role == 0], weights=task.weights[task.role == 0]),
        "copy_mse": np.average(row_mse[task.role == 1], weights=task.weights[task.role == 1]),
        "bos_mse": row_mse[0],
        "dormant_bos_top1": np.mean(winners[dormant] == 0),
        "dormant_bos_mass": probs[dormant, 0].mean(),
        "dormant_self_top1": np.mean(winners[dormant] == 2),
        "dormant_self_mass": probs[dormant, 2].mean(),
        "copy_prev_top1": np.mean(winners[copy] == 1),
        "copy_prev_mass": probs[copy, 1].mean(),
        "dormant_bos_margin": (scores[dormant, 0] - scores[dormant, 1:].max(axis=1)).mean(),
        "copy_prev_margin": (scores[copy, 1] - scores[copy][:, [0, 2]].max(axis=1)).mean(),
        "c_qk": norm2["WQ"] + norm2["WK"], "c_vo": norm2["WV"] + norm2["WO"],
        "c_mlp": norm2["W1"] + norm2["W2"]
    }


def train(config):
    T, seed, lam, steps, weights_dir = config
    task = ThreeKeyTask(T)
    p = initialize(task, seed)
    m, v = ({k: np.zeros_like(a) for k, a in p.items()} for _ in range(2))
    checkpoints, trace = [], []
    remaining = list(THRESHOLDS)
    meta = {"T": T, "seed": seed, "penalty": lam}
    prev_mse = np.nan
    for step in range(steps + 1):
        state = forward(task, p)
        mse = state[0]
        if not np.isfinite(mse):
            raise FloatingPointError(f"Nonfinite MSE: {meta}, step {step}")
        crossed = [threshold for threshold in remaining if mse <= threshold]
        if step % 10 == 0 or crossed or step == steps:
            row = {**meta, "step": step, **measure(task, p, state)}
            if step % 10 == 0:
                trace.append(row)
            for threshold in crossed:
                checkpoints.append(dict(row, checkpoint=f"first_{threshold}", previous_mse=prev_mse))
                remaining.remove(threshold)
            if step == steps:
                checkpoints.append(dict(row, checkpoint="final", previous_mse=prev_mse))
                break
        g = gradients(task, p, state, lam)
        rate = 0.003 * .5 * (1 + np.cos(np.pi * step / steps))
        for k in NAMES:
            m[k] *= 0.9
            m[k] += 0.1 * g[k]
            v[k] *= 0.999
            v[k] += 0.001 * (g[k] ** 2)
            p[k] -= rate * (m[k] / (1 - 0.9 ** (step + 1))) / (
                np.sqrt(v[k] / (1 - 0.999 ** (step + 1))) + 1e-8)
        prev_mse = mse
    if weights_dir is not None:
        np.savez(weights_dir / f"T{T}_seed{seed}_lambda{lam:g}.npz", **p)
    return checkpoints, trace


def self_test():
    task = ThreeKeyTask(4)
    p = initialize(task, 2)
    lam = 3e-4
    state = forward(task, p)
    g = gradients(task, p, state, lam)
    rng = np.random.default_rng(9)
    for name in NAMES:
        direction = rng.normal(size=p[name].shape)
        direction /= np.linalg.norm(direction)
        values = []
        for sign in (-1, 1):
            probe = {**p, name: p[name] + sign * 1e-6 * direction}
            values.append(forward(task, probe)[0] + lam * sum(np.sum(a * a) for a in probe.values()))
        np.testing.assert_allclose((values[1] - values[0]) / 2e-6, np.vdot(g[name], direction),
                                   rtol=2e-6, atol=2e-9)
    np.testing.assert_allclose(task.weights.sum(), 1.)
    assert np.all(state[3][~task.mask] == 0) and np.all(state[3][0] == [1, 0, 0])
    # Brute force independent softmax, forward and targets over all role sequences.
    losses = []
    for roles in itertools.product((0, 1), repeat=task.T):
        ids = [0] + [t + role * task.T for t, role in enumerate(roles, 1)]
        for t, query in enumerate(ids):
            keys = sorted({0, max(0, t - 1), t})
            x, cand = task.emb[query], task.emb[[ids[j] for j in keys]]
            scores = (cand @ p["WK"].T) @ (p["WQ"] @ x) / np.sqrt(task.d)
            weights = np.exp(scores - scores.max())
            weights /= weights.sum()
            r = x + p["WO"] @ p["WV"] @ (weights @ cand)
            z = np.sqrt(task.d) * r / np.linalg.norm(r)
            out = r + p["W2"] @ np.maximum(p["W1"] @ z, 0)
            target = x if t == 0 else x + task.emb[ids[t-1] if t > 1 and roles[t-1] else query]
            losses.append(np.mean((out - target) ** 2))
    np.testing.assert_allclose(state[0], np.mean(losses), rtol=1e-13)
    print("All six gradient checks, masked boundaries and exhaustive population MSE passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=[8, 16])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--penalties", nargs="+", type=float, default=[0., 1e-5, 1e-4, 3e-4])
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("learned_routes.csv"))
    parser.add_argument("--trace", type=Path, default=Path("learned_routes_trace.csv.gz"))
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.weights_dir:
        args.weights_dir.mkdir(parents=True, exist_ok=True)
    configs = [(T, seed, lam, args.steps, args.weights_dir) for T, seed, lam
               in itertools.product(args.lengths, args.seeds, args.penalties)]
    with ProcessPoolExecutor(args.jobs) as pool, args.output.open("w", newline="") as out, \
            gzip.open(args.trace, "wt", newline="") as trace_file:
        result_writer = trace_writer = None
        for checkpoints, trace in pool.map(train, configs):
            if result_writer is None:
                result_writer = csv.DictWriter(out, fieldnames=list(checkpoints[0]))
                result_writer.writeheader()
                trace_writer = csv.DictWriter(trace_file, fieldnames=list(trace[0]))
                trace_writer.writeheader()
            result_writer.writerows(checkpoints)
            trace_writer.writerows(({k: f"{x:.9g}" if isinstance(x, (np.floating, float))
                                     else x for k, x in row.items()} for row in trace))
            out.flush()
            trace_file.flush()
            last = checkpoints[-1]
            print(f"T={last['T']} seed={last['seed']} penalty={last['penalty']:g} done", flush=True)


if __name__ == "__main__":
    main()

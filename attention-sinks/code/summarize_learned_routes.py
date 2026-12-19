"""Print the prespecified paired routing analyses from train_learned_routes.py.

python summarize_learned_routes.py > routing_summary.md
"""
import argparse
import csv
import gzip
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
LENGTHS = (8, 16)
SEEDS = range(5)
PENALTIES = (0., 1e-5, 1e-4, 3e-4)
TARGETS = (1e-3, 1e-2, 1e-4)
ROUTING = ("dormant_bos_top1", "dormant_bos_mass", "copy_prev_top1", "copy_prev_mass")
ROLES = ("dormant_mse", "copy_mse")


def load(path, last_key):
    records = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as source:
        for data in csv.DictReader(source):
            row = {k: (v if k == "checkpoint" else float(v)) for k, v in data.items()}
            key = int(row["T"]), int(row["seed"]), row["penalty"], row[last_key]
            if key in records:
                raise ValueError(f"Duplicate row {key} in {path}")
            records[key] = row
    return records


def role_match(weak, strong):
    return all(.8 * weak[field] <= strong[field] <= 1.25 * weak[field] for field in ROLES)


def crossing_pair(checkpoints, length, seed, target):
    tag = f"first_{target}"
    weak, strong = (checkpoints.get((length, seed, lam, tag)) for lam in (0., 3e-4))
    if weak is None or strong is None:
        missing = [arm for arm, row in zip(("zero", "strong"), (weak, strong)) if row is None]
        return weak, strong, "missed " + " and ".join(missing)
    if min(weak["mse"], strong["mse"]) < .9 * target:
        return weak, strong, "overshoot"
    return weak, strong, "role match" if role_match(weak, strong) else "role mismatch"


def latest_time_pair(trace, length, seed):
    for step in range(5990, 0, -10):
        weak, strong = (trace[length, seed, lam, step] for lam in (0., 3e-4))
        low, high = sorted((weak["mse"], strong["mse"]))
        if 1e-4 <= low and high <= 1e-2 and high <= 1.1 * low and role_match(weak, strong):
            return weak, strong, "role match"
    return None, None, "no shared step"


def fmt(row, metric):
    if row is None:
        return "–"
    return f"{row[metric]:.5g}"


def summarize_pairs(rows):
    print("| Seed | Status | Steps (0/strong) | MSE (0/strong) | Dormant MSE ratio | Copy MSE ratio | Δ BOS top-1 | Δ BOS mass | Δ copy prev top-1 | Δ copy prev mass |")
    print("|---:|---|---|---|---:|---:|---:|---:|---:|---:|")
    for seed, (weak, strong, status) in zip(SEEDS, rows):
        steps = f"{fmt(weak, 'step')}/{fmt(strong, 'step')}"
        errors = f"{fmt(weak, 'mse')}/{fmt(strong, 'mse')}"
        entries = []
        if weak is not None and strong is not None:
            entries.extend(f"{strong[field] / weak[field]:.4f}" for field in ROLES)
            entries.extend(f"{strong[field] - weak[field]:+.4f}" for field in ROUTING)
        else:
            entries = ["–"] * 6
        print(f"| {seed} | {status} | {steps} | {errors} | " + " | ".join(entries) + " |")

    for name, statuses in (("overall match", ("role match", "role mismatch")),
                           ("role match", ("role match",))):
        selected = [(w, s) for w, s, status in rows if status in statuses]
        print(f"\n{name} (n={len(selected)})")
        if not selected:
            continue
        for metric in ROUTING:
            differences = [s[metric] - w[metric] for w, s in selected]
            increases = sum(d > 1e-8 for d in differences)
            decreases = sum(d < -1e-8 for d in differences)
            ties = len(selected) - increases - decreases
            print(f"- {metric}: {mean(w[metric] for w, _ in selected):.5f} to "
                  f"{mean(s[metric] for _, s in selected):.5f}; mean Δ={mean(differences):+.5f}; "
                  f"(+,0,−)={increases},{ties},{decreases}")
    print()


def summarize_arms(checkpoints, length, tag):
    metrics = ("step", "mse", *ROLES, *ROUTING, "dormant_bos_margin", "copy_prev_margin",
               "c_qk", "c_vo", "c_mlp")
    print(f"### {tag}\n")
    print("| λ | n | " + " | ".join(metrics) + " |")
    print("|---:|---:|" + "---:|" * len(metrics))
    for lam in PENALTIES:
        rows = [checkpoints[length, seed, lam, tag] for seed in SEEDS
                if (length, seed, lam, tag) in checkpoints]
        values = [f"{mean(row[m] for row in rows):.6g}" for m in metrics] if rows else ["–"] * len(metrics)
        print(f"| {lam:g} | {len(rows)} | " + " | ".join(values) + " |")
    print()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", type=Path, default=ROOT / "learned_routes.csv")
    p.add_argument("--trace", type=Path, default=ROOT / "learned_routes_trace.csv.gz")
    args = p.parse_args()
    checkpoints = load(args.checkpoints, "checkpoint")
    trace = load(args.trace, "step")
    expected = {(length, seed, lam) for length in LENGTHS for seed in SEEDS for lam in PENALTIES}
    if {key[:3] for key in checkpoints if key[-1] == "final"} != expected:
        raise ValueError("Expected a final checkpoint for every prespecified arm")
    for key in expected:
        if checkpoints[(*key, "final")]["step"] != 6000:
            raise ValueError(f"Wrong training budget for {key}")
    print("# Learned routing under a norm penalty\n")
    print("Frequencies and attention masses are fractions. Differences are strong penalty minus zero penalty.\n")
    for length in LENGTHS:
        print(f"## T = {length}\n")
        summarize_arms(checkpoints, length, "final")
        for target in TARGETS:
            summarize_arms(checkpoints, length, f"first_{target}")
            summarize_pairs([crossing_pair(checkpoints, length, seed, target) for seed in SEEDS])
        print("### Latest matched step on the shared grid\n")
        summarize_pairs([latest_time_pair(trace, length, seed) for seed in SEEDS])


if __name__ == "__main__":
    main()

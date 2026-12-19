# Reproducing the attention experiments

The section, theorem and figure numbers below refer to the
[extended paper](../paper/preprint.pdf). All experiments run on a CPU.
The inputs are generated from the backcopy task. No model or dataset download
is needed.

Run the commands from this directory. Use a separate Python environment for
these experiments. The repository root contains a different project.

## Check the results without training

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python check_constructions.py
python train_sink_blocks.py --self-test
python train_learned_routes.py --self-test
python summarize_learned_routes.py > routing_summary.md
python make_figures.py --outdir reproduced_figures
```

- [Construction checks](check_constructions.py) evaluate the block in float64
  and test margins, outputs, costs and the geometric inequalities.
  [Reference output](check_constructions_output.txt) includes all 35 checks.
  At T = 128, d = 132 and κ = 4, the explicit sink costs 800.3 and the
  diagonal routing lower bound is 823.3 (slide 7).
- [Figure generation](make_figures.py) uses analytic expressions for Figures
  1, 2, 3 and 5. Figure 4 uses the [20 trained blocks](results/trained_sink_blocks.csv).
  The [reference figures](figures/) are included.
- [Routing summary](summarize_learned_routes.py) reads the [checkpoints](learned_routes.csv)
  and [training traces](learned_routes_trace.csv.gz). It compares four penalty
  levels, checks the 40 final checkpoints and reports matched-error comparisons.

## Repeat the training

These commands write to a separate directory and leave the reference CSV files intact.

```bash
mkdir -p rerun
export OPENBLAS_NUM_THREADS=1
python train_sink_blocks.py --out rerun/trained_sink_blocks.csv
python make_figures.py --results rerun/trained_sink_blocks.csv --outdir rerun/figures
python train_learned_routes.py --jobs 4 --output rerun/learned_routes.csv --trace rerun/learned_routes_trace.csv.gz
python summarize_learned_routes.py --checkpoints rerun/learned_routes.csv --trace rerun/learned_routes_trace.csv.gz > rerun/routing_summary.md
```

**Prescribed routing.** [The first experiment](train_sink_blocks.py) fixes the
attention pattern. Dormant tokens read BOS. Copy tokens read their predecessor,
or themselves at the first context position. We train four matrices for
20,000 Adam updates at d = T + 4, with batch size 256, MLP width 4(T + 1)
and penalty 0.0001. Each row represents one length and seed.
The [training log](train_sink_blocks_output.txt) gives the means and sample
standard deviations used in slide 8.

| T | Mean MLP cost | Sample SD | Explicit MLP cost |
|---:|---:|---:|---:|
| 4 | 10.826 | 0.248 | 14.142 |
| 8 | 18.697 | 0.090 | 25.456 |
| 16 | 32.491 | 0.183 | 48.083 |
| 32 | 62.761 | 1.553 | 93.338 |

The column `rel_err_dormant` measures relative output error on the all-dormant
sequence. The dotted curve is the mean of `bound_theorem_3_3` at each length.
That bound accounts for the nuclear norm of the centered output error.

**Learned routing.** [The second experiment](train_learned_routes.py) trains all
six matrices for 6,000 Adam updates. Softmax can select BOS, the previous
token or the current token where available. We use T = 8 and 16, five seeds,
and penalties 0, 0.00001, 0.0001 and 0.0003. The checkpoint file records the
first crossing of each attainable error threshold and the final state.
The trace records every tenth update. Appendix I describes the comparison
at matched overall and per-role errors.

The original fixed-route runs used NumPy 2.4.4 and the learned-route runs
used NumPy 2.3.5. The supplied requirements pin the environment for the first
experiment. BLAS and NumPy versions can change individual runs through
rounding. Both self-tests check gradients and the population objective by
enumerating all role sequences at small lengths.

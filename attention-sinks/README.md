# Sink vs. Diagonal Attention

**Dmitrii Vasilenko and Andrey Grabovoy**

Moscow Institute of Physics and Technology · Fall 2026

When a token needs no information from its neighbors, an attention head can
read the first token (a sink) or the token itself (diagonal attention). We
study how much each solution costs in squared weight norms on the bigram
backcopy task. A sink can reduce the cost of routing, but the MLP still has
to produce a different update at each dormant position.

## Papers

- [Sink vs. Diagonal Attention: Sharpened Cost Bounds and Comparison Regimes](paper/axiom.pdf).
  Accepted at the [AXIOM Workshop at NeurIPS 2026](https://axiom-neurips2026.github.io/).
  The link above opens the authors’ copy. The workshop record is on
  [OpenReview](https://openreview.net/forum?id=PcyRPozsBF).
- [The Parameter Cost of Attention Sinks: Unconditional Linear Bounds and Positional Geometry](paper/preprint.pdf).
  This extended preprint is under review at a conference. It proves a linear
  MLP cost bound for orthogonal positions even when the first token contributes
  a nonzero update, and studies how positional geometry changes the result.

## Presentation and experiments

The [nine-slide presentation](slides/main.pdf) covers both papers.
The [Beamer source](slides/main.tex) compiles with two runs of pdfLaTeX.
All diagrams are drawn in TikZ.

The [code and results](code/) reproduce the constructions, training
experiments and figures in the extended paper. The experiments use synthetic
role assignments and run on a CPU.

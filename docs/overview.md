# Concepts

PyDMB applies information- and graph-theoretic tools to networks of interacting
units (neurons, cells, agents) to describe how they keep a boundary between
"self" and "environment" while still exchanging information.

## Markov blanket

For a node `X` in a system `S`, the **Markov blanket** `B(X)` is the minimal set
of nodes that renders `X` conditionally independent of the rest of the system:
given `B(X)`, no other node adds information about `X`. In active-inference
terms it is the node's sensory and active states — everything that mediates its
coupling to the world.

## Information flow

PyDMB measures how much information moves between nodes and across boundaries:

- **Mutual information (MI)** between node state time series, with several
  estimators (Kraskov/KSG for continuous data, a Gaussian estimator, and a
  discrete/binned estimator).
- **Transfer entropy (TE)** for directed, time-lagged influence.
- **Information decomposition** to separate how much a node's state depends on
  its blanket versus the rest of the system.

## Dysfunction index

The dysfunction index measures how much a node depends on parts of the system
*outside* its blanket, normalized by the node's entropy:

```
ψ(t) = I(X(t); S \ (X(t) ∪ B(t))) / H(X(t))
```

A low value means the node's state is explained by its blanket (a well-formed
boundary); a rising value means the boundary is leaking — the node is being
driven by the environment it should be shielded from.

## Selectability

Selectability quantifies a system's capacity to explore states and adapt while
keeping functional boundaries, using a variational free-energy framing. PyDMB
computes it at network level (global selectability, complexity, landscape) and
at node level (per-node selectability, local complexity, dysfunction).

`SelectabilityAnalyzer.calculate_selectability_derivatives` measures local
stability as the inverse population standard deviation over a window of
`min(20, n_steps // 4)` steps on each side. A trajectory with fewer than five
values gives every step an empty window. Those stability values, the adaptive
noise, their means, the diffusion coefficient and the lag-1 stability
correlation are then undefined and reported as NaN. The correlation is also NaN
when either lagged series is constant. The result's `support` entry records the
window size, the smallest window count and which statistics are defined. No
probability floor or substitute window is applied. The weighted free-energy and
complexity derivatives stay finite. A trajectory with fewer than two values is
refused and returns an empty result.

## Perturbation and recovery

The perturbation framework damages a network (topology, dynamics, or both) and
measures how it recovers, producing recovery metrics and averaged recovery
trajectories across magnitudes and parameters.

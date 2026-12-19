"""Experiments with spectral neurons.

A spectral neuron predicts an ordered eigenvalue of a symmetric matrix
whose entries are affine functions of the input. We study how prediction
error varies with matrix dimension and training sample size, how to impose
monotonicity in selected features and how tightly spectral norms bound the
sensitivity of a fitted model.

The studies in `paper.experiments` produce the tables used by the analysis
notebooks. The corresponding figure functions are in `paper.plotting`.
"""

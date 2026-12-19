"""Distinguishing signal from background in simulated particle collisions.

Each row of the headerless HIGGS CSV file contains a binary label and
28 features. The first 21 describe the particles and missing energy in
one collision. The remaining seven are masses derived from those
measurements. `FEATURE_NAMES` lists the features in file order.

By default we use the first ten million events for training, the next
500,000 for validation and the final 500,000 for testing. During the
initial read, `prepare_corpus` computes feature means and population
standard deviations from the training events alone. A constant feature
gets a scale of one. `HiggsTask` applies the same standardization to all
three sets as it reads each batch.
"""

from .corpus import (
    FEATURE_NAMES,
    NUM_FEATURES,
    OFFICIAL_LAYOUT,
    HiggsCorpus,
    HiggsLayout,
    prepare_corpus,
)
from .task import HiggsTask

__all__ = [
    "FEATURE_NAMES",
    "NUM_FEATURES",
    "OFFICIAL_LAYOUT",
    "HiggsCorpus",
    "HiggsLayout",
    "HiggsTask",
    "prepare_corpus",
]

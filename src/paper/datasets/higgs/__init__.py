"""Classify simulated particle collisions as signal or background.

Each row of the headerless HIGGS CSV begins with the binary label, followed
by 21 measured features and seven derived masses in FEATURE_NAMES order.
The default split keeps the first ten million events for training, the
next 500,000 for validation and the final 500,000 for testing.

prepare_corpus writes the raw values to memory maps and computes means
and population standard deviations over the training prefix in one pass.
HiggsTask applies those statistics when gathering a batch of B events.
A constant feature uses scale one. The model sees a (B, 28) tensor and
the loss sees B labels.

Training follows cached permutations, so different models can see the
same stream even when a budget spans several passes. Both holdouts keep
file order.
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

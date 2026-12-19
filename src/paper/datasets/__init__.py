"""Turn source observations into the tensor batches consumed by training.

Start in the dataset package for the meaning of a row and the split rule.
Each task supplies model inputs and a target tensor. Dense inputs are a
one-tuple (x,). Sparse Criteo inputs contain IDs and optionally weights.

HIGGS and Criteo stream fixed splits from memory maps and share shuffled
row orders. NIST and rainfall fit on nested subsets of whole days or
stations. Synthetic tasks draw new inputs from a known target function.
"""

from .corpus import Corpus, default_cache_dir
from .shuffling import ShuffledEpochs
from .standardization import Standardizer

__all__ = ["Corpus", "ShuffledEpochs", "Standardizer", "default_cache_dir"]

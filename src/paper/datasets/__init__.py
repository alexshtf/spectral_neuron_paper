"""Training and evaluation data for the spectral neuron experiments.

A task supplies batches of input and target tensors for one fit. It
determines which observations to include and how to transform them.

Training size has a different interpretation in each study. In synthetic
regression it counts independent draws from a fixed domain. In HIGGS and
Criteo it counts examples processed, including repeated passes through
the training set. For solar power and rainfall we count days and stations,
respectively, so samples of equal size can contain different numbers of
observations.
"""

from .corpus import Corpus, CorpusTask, default_cache_dir
from .shuffling import ShuffledEpochs
from .standardization import Standardizer

__all__ = ["Corpus", "CorpusTask", "ShuffledEpochs", "Standardizer", "default_cache_dir"]

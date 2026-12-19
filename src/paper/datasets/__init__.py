"""Dataset-specific tasks and the shared memory-mapped corpus interface."""

from .corpus import Corpus, default_cache_dir
from .shuffling import ShuffledEpochs

__all__ = ["Corpus", "ShuffledEpochs", "default_cache_dir"]

"""Predict clicks from the Criteo display advertising challenge data.

Each line of train.txt is one ad impression. The tab-separated fields are
a click label (0 or 1), 13 integers I1–I13 and 26 hashed categories C1–C26.
An empty field means missing. We keep file order and split at 80% and 90%
of the rows for training, validation and test.

Follow an impression through four steps.

1. prepare_corpus parses the TSV once into memory-mapped columns. Keeping
   integers and hashes lets different models reuse the same raw data.
2. fit_preprocessors samples training rows only. Both encodings build a
   vocabulary per categorical field and reserve separate IDs for missing
   and rare or unseen values. The bucket encoding groups large integers
   into logarithmic buckets. The hybrid encoding gives positive integers
   a weight based on standardized log1p and encodes other values by ID.
3. prepare_encoded_data applies those rules to every split. A local ID
   fits in 16 bits because it only indexes one field's vocabulary.
4. CriteoTask adds each field's offset to address a single embedding table.
   A batch of B impressions has IDs of shape (B, 39), optional weights of
   the same shape and B binary labels. Omitted weights are all one.
"""

from .corpus import (
    MISSING_NUMERIC,
    NUM_CATEGORICAL_FIELDS,
    NUM_FIELDS,
    NUM_NUMERIC_FIELDS,
    CriteoCorpus,
    prepare_corpus,
)
from .encoding import EncodedData, load_encoded, prepare_encoded_data
from .preprocessing import (
    BucketPreprocessor,
    HybridPreprocessor,
    PreprocessingKind,
    fit_preprocessors,
    load_preprocessor,
)
from .task import CriteoTask

__all__ = [
    "MISSING_NUMERIC",
    "NUM_CATEGORICAL_FIELDS",
    "NUM_FIELDS",
    "NUM_NUMERIC_FIELDS",
    "BucketPreprocessor",
    "CriteoCorpus",
    "CriteoTask",
    "EncodedData",
    "HybridPreprocessor",
    "PreprocessingKind",
    "fit_preprocessors",
    "load_encoded",
    "load_preprocessor",
    "prepare_corpus",
    "prepare_encoded_data",
]

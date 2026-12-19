"""Click prediction on the Criteo dataset.

Each line of `train.txt` describes one ad impression. The tab-separated
fields are a binary click indicator, 13 integers (`I1` to `I13`) and 26
categorical values (`C1` to `C26`) encoded as hexadecimal hashes. Empty
fields indicate missing values. In file order, the first 80% of rows
form the training set, the next 10% the validation set and the last 10%
the test set.

We compare two encodings of the integer fields. The bucket encoding
groups large values into logarithmic intervals. The hybrid encoding
assigns all positive values in a field the same feature ID and weights
each value x by its standardized `log(1 + x)`. The two encodings share
a categorical vocabulary for each of the 26 remaining fields. Within a
field we distinguish missing values from rare or previously unseen
categories. We fit each vocabulary on training impressions alone.

The function `prepare_corpus` parses the source file once. We fit the
encodings to a common sample of training rows with `fit_preprocessors`
and apply them to all three sets with `prepare_encoded_data`. Each
`CriteoTask` reads the resulting arrays in minibatches.
"""

from .corpus import (
    MISSING_NUMERIC,
    NUM_CATEGORICAL_FIELDS,
    NUM_FIELDS,
    NUM_NUMERIC_FIELDS,
    CriteoCorpus,
    prepare_corpus,
)
from .encoding import EncodedData, prepare_encoded_data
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
    "load_preprocessor",
    "prepare_corpus",
    "prepare_encoded_data",
]

"""The Criteo batches must reproduce the features computed from the raw fields.

The tests compare both encodings before and after saving them to disk,
where each field has its own numbering scheme for feature IDs.
"""

from compression import zstd
from pathlib import Path

import numpy as np
import pytest

from paper.datasets.criteo import (
    MISSING_NUMERIC,
    NUM_CATEGORICAL_FIELDS,
    NUM_NUMERIC_FIELDS,
    BucketPreprocessor,
    CriteoTask,
    HybridPreprocessor,
    fit_preprocessors,
    load_preprocessor,
    prepare_corpus,
    prepare_encoded_data,
)
from paper.datasets.criteo.preprocessing import _bucket_numeric
from tests.datasets.criteo_sample import write_tiny_criteo

# Field encodings with hand-built vocabularies


def test_logarithmic_buckets_keep_small_integers():
    values = np.array([MISSING_NUMERIC, -1, 0, 1, 2, 3, 21], dtype=np.int32)
    buckets = _bucket_numeric(values)

    assert buckets.tolist() == [0, -1, 0, 1, 2, 3, 11]


def test_bucket_ids_distinguish_missing_unknown_and_observed_values():
    minimums = np.zeros(NUM_NUMERIC_FIELDS, dtype=np.int32)
    maximums = np.full(NUM_NUMERIC_FIELDS, 5, dtype=np.int32)
    preprocessor = BucketPreprocessor(_categorical_vocabularies(), minimums, maximums)
    numerics = np.full((4, NUM_NUMERIC_FIELDS), 7, dtype=np.int32)
    numerics[:, 0] = [MISSING_NUMERIC, -1, 3, 7]
    categoricals = np.full((4, NUM_CATEGORICAL_FIELDS), 7, dtype=np.uint32)
    categoricals[:, 0] = [0, 8, 7, 9]

    feature_ids, feature_values = preprocessor.encode(numerics, categoricals)

    offsets = np.concatenate(
        (
            np.arange(NUM_NUMERIC_FIELDS) * 8,
            NUM_NUMERIC_FIELDS * 8 + np.arange(NUM_CATEGORICAL_FIELDS) * 4,
        )
    )
    np.testing.assert_array_equal(preprocessor.field_offsets, offsets)
    assert np.all(feature_ids >= 0)
    assert np.all(feature_ids < preprocessor.field_sizes)
    assert feature_ids[:, 0].tolist() == [0, 1, 5, 7]
    assert feature_ids[:, NUM_NUMERIC_FIELDS].tolist() == [0, 1, 2, 3]
    assert preprocessor.field_offsets.dtype == np.int32
    assert feature_values is None


def test_hybrid_preprocessor_separates_special_and_positive_values():
    negatives = (np.array([-2, -1], dtype=np.int32),) + tuple(
        np.array([], dtype=np.int32) for _ in range(NUM_NUMERIC_FIELDS - 1)
    )
    preprocessor = HybridPreprocessor(
        _categorical_vocabularies(),
        negatives,
        positive_mean=np.zeros(NUM_NUMERIC_FIELDS),
        positive_scale=np.ones(NUM_NUMERIC_FIELDS),
    )
    numerics = np.ones((6, NUM_NUMERIC_FIELDS), dtype=np.int32)
    numerics[:, 0] = [MISSING_NUMERIC, -3, -2, -1, 0, 1_000_000]
    categoricals = np.full((6, NUM_CATEGORICAL_FIELDS), 7, dtype=np.uint32)

    feature_ids, feature_values = preprocessor.encode(numerics, categoricals)

    assert feature_ids[:, 0].tolist() == [0, 2, 3, 4, 1, 5]
    assert feature_values[:5, 0].tolist() == [1.0] * 5
    assert feature_values[5, 0] == np.float32(np.log1p(1_000_000))

    ids, weights = preprocessor.encode(numerics[-1], categoricals[-1])
    np.testing.assert_array_equal(ids, feature_ids[-1])
    np.testing.assert_array_equal(weights, feature_values[-1])


def _categorical_vocabularies() -> tuple[np.ndarray, ...]:
    return tuple(np.array([7, 9], dtype=np.uint32) for _ in range(NUM_CATEGORICAL_FIELDS))


# Learn the encodings and check the cached arrays


def test_prepare_corpus_streams_zstd_source(tmp_path):
    raw_path = tmp_path / "train.txt"
    write_tiny_criteo(raw_path, rows=17)
    # Include an empty category, the two hashes that share ID 1 and a high-bit hash.
    lines = raw_path.read_text().splitlines()
    for i, value in enumerate(["", "00000000", "00000001", "ABCDef01"]):
        fields = lines[i].split("\t")
        fields[1 + NUM_NUMERIC_FIELDS] = value
        lines[i] = "\t".join(fields)
    raw_path.write_text("\n".join(lines) + "\n")
    compressed_path = _compress_zstd(raw_path)

    corpus = prepare_corpus(compressed_path, tmp_path / "cache", chunk_size=5)

    assert corpus.rows == 17
    np.testing.assert_array_equal(
        corpus.labels(),
        [int(row % 4 == 0) for row in range(17)],
    )
    np.testing.assert_array_equal(corpus.categoricals()[:4, 0], [0, 1, 1, 0xABCDEF01])
    np.testing.assert_array_equal(corpus.numerics()[:2, 2], [MISSING_NUMERIC, 3])
    assert not raw_path.exists()


def _compress_zstd(path: Path) -> Path:
    compressed = path.with_name(f"{path.name}.zstd")
    compressed.write_bytes(zstd.compress(path.read_bytes(), level=3))
    path.unlink()
    return compressed


def test_bucket_field_missing_throughout_the_fit_sample(tmp_path):
    raw_path = tmp_path / "train.txt"
    write_tiny_criteo(raw_path, rows=2)
    corpus = prepare_corpus(raw_path, tmp_path / "cache")
    # The third integer is missing in the only training row.
    paths = fit_preprocessors(corpus, ("bucket",), sample_size=1, sample_seed=0, min_count=1)
    encoder = load_preprocessor(paths["bucket"])
    ids, _ = encoder.encode(corpus.numerics(), corpus.categoricals())
    assert encoder.field_sizes[2] == 2
    assert ids[:, 2].tolist() == [0, 1]


def test_hybrid_preprocessor_fits_sampled_positive_statistics(tmp_path):
    raw_path = tmp_path / "train.txt"
    cache_dir = tmp_path / "cache"
    write_tiny_criteo(raw_path)

    corpus = prepare_corpus(
        raw_path,
        cache_dir,
        chunk_size=23,
    )
    paths = fit_preprocessors(
        corpus,
        ("hybrid",),
        sample_size=8,
        sample_seed=7,
        min_count=2,
    )

    hybrid = load_preprocessor(paths["hybrid"])
    rows = np.random.default_rng(7).choice(corpus.train_stop, size=8, replace=False, shuffle=False)
    sampled = corpus.numerics()[rows, 0]
    positive = np.log1p(sampled[sampled > 0])
    assert isinstance(hybrid, HybridPreprocessor)
    np.testing.assert_allclose(hybrid.positive_mean[0], positive.mean())
    scale = positive.std()
    np.testing.assert_allclose(hybrid.positive_scale[0], scale if scale > 0 else 1.0)


def test_encoded_cache_matches_preprocessor_with_local_ids(encoded_variants):
    corpus, variants = encoded_variants
    for preprocessor, encoding in variants.values():
        ids, weights = encoding.arrays()
        assert ids.dtype == np.uint16
        expected_ids, expected_weights = preprocessor.encode(
            corpus.numerics(), corpus.categoricals()
        )
        np.testing.assert_array_equal(ids, expected_ids)
        if expected_weights is None:
            assert weights is None
        else:
            assert weights.shape == (corpus.rows, NUM_NUMERIC_FIELDS)
            np.testing.assert_array_equal(weights, expected_weights)


# Read sequential holdouts and shuffled training batches


def test_criteo_task_respects_holdout_boundaries(encoded_variants):
    corpus, variants = encoded_variants
    _, data = variants["bucket"]
    task = CriteoTask(corpus, data_seed=7, batch_size=4, encoding=data)

    val_labels = np.concatenate([labels.numpy() for *_, labels in task.val_batches()])
    test_labels = np.concatenate([labels.numpy() for *_, labels in task.test_batches()])
    labels = corpus.labels()
    np.testing.assert_array_equal(val_labels, labels[corpus.train_stop : corpus.val_stop])
    np.testing.assert_array_equal(test_labels, labels[corpus.val_stop :])


def test_criteo_task_gathers_shuffled_training_batches(encoded_variants):
    corpus, variants = encoded_variants
    batch_size = 4
    order = corpus.shuffled_epochs(7)
    order.prepare(2)
    train_size = corpus.train_stop + 3
    expected_rows = np.concatenate(list(order.batches(train_size, batch_size)))

    for preprocessor, data in variants.values():
        task = CriteoTask(corpus, 7, batch_size, data)
        batches = list(task.train_batches(train_size))
        ids = np.concatenate([ids.numpy() for ids, *_ in batches])
        labels = np.concatenate([labels.numpy() for *_, labels in batches])
        local, numeric_weights = preprocessor.encode(
            corpus.numerics()[expected_rows], corpus.categoricals()[expected_rows]
        )
        assert ids.dtype == np.int32
        np.testing.assert_array_equal(ids, local + preprocessor.field_offsets)
        np.testing.assert_array_equal(labels, corpus.labels()[expected_rows])
        if numeric_weights is None:
            assert all(len(batch) == 2 for batch in batches)
        else:
            weights = np.concatenate([w.numpy() for _, w, _ in batches])
            np.testing.assert_array_equal(weights[:, :NUM_NUMERIC_FIELDS], numeric_weights)
            np.testing.assert_array_equal(weights[:, NUM_NUMERIC_FIELDS:], 1)


# Shared encoded data and comparisons


@pytest.fixture
def encoded_variants(tmp_path):
    """Fit both encodings to the same impressions and write each set in several chunks."""
    raw_path = tmp_path / "train.txt"
    cache_dir = tmp_path / "cache"
    write_tiny_criteo(raw_path, rows=103)
    corpus = prepare_corpus(raw_path, cache_dir)
    paths = fit_preprocessors(
        corpus,
        ("bucket", "hybrid"),
        sample_size=8,
        sample_seed=0,
        min_count=2,
    )
    return corpus, {
        kind: (
            load_preprocessor(path),
            prepare_encoded_data(corpus, path, chunk_size=3),
        )
        for kind, path in paths.items()
    }

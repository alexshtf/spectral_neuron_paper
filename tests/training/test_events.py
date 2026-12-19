"""A checkpoint must describe the model immediately after the requested update.

Pausing to evaluate the model should leave subsequent updates unchanged.
The timing tests distinguish the time spent training from the time spent
evaluating the model while training is paused.
"""

import fitstream as fts
import pytest
import torch
from torch import nn

from paper.models import SparseLinear, make_seeded_model
from paper.training import (
    BINARY_OBJECTIVE,
    evaluate_on,
    evaluate_regression,
    train_blocks,
    train_events,
    validate_checkpoints,
)
from paper.training.events import _adam_optimizers

# Budget boundaries and optimizer choice


def test_only_the_last_checkpoint_can_end_on_a_short_batch():
    validate_checkpoints((4, 8, 11), batch_size=4)
    validate_checkpoints((1,), batch_size=8)


def test_nonterminal_checkpoints_must_align_with_batches():
    with pytest.raises(ValueError, match="nonterminal checkpoints"):
        validate_checkpoints((1, 2, 5), batch_size=4)


def test_binary_models_use_adam_and_sparse_adam():
    optimizers = _adam_optimizers(SparseLinear(3, 1), lr=0.1)

    assert tuple(map(type, optimizers)) == (torch.optim.Adam, torch.optim.SparseAdam)


# Exactly one pass through the requested examples


@pytest.mark.parametrize(
    ("batch_sizes", "message"),
    [
        ((2,), "reached 2 examples; expected checkpoint 3"),
        ((4,), "reached 4 examples; expected checkpoint 3"),
        ((3, 1), "yielded more than 3 examples"),
    ],
)
def test_trainer_asserts_actual_example_count(batch_sizes, message):
    batches = [(torch.zeros(n, 1), torch.zeros(n, 1)) for n in batch_sizes]

    with pytest.raises(AssertionError, match=message):
        list(
            train_events(
                batches,
                nn.Linear(1, 1),
                lr=0.1,
                checkpoints=(3,),
                loss=nn.functional.mse_loss,
            )
        )


def test_checkpoint_counts_include_the_last_short_batch():
    batches = fts.iter_batches(
        torch.zeros(7, 1, dtype=torch.long),
        torch.ones(7, 1),
        torch.zeros(7),
        batch_size=2,
        shuffle=False,
    )
    model = SparseLinear(num_features=1, num_fields=1)
    events = list(
        train_events(batches, model, lr=0.1, checkpoints=(4, 7), loss=BINARY_OBJECTIVE.loss)
    )

    assert [(event["step"], event["train_size"]) for event in events] == [
        (2, 4),
        (4, 7),
    ]
    assert all("train_seconds" in event and event["model"] is model for event in events)
    assert all(isinstance(event, fts.Event) for event in events)


# Model state at and after a checkpoint


def test_checkpoint_metrics_describe_post_update_model():
    x = torch.ones(1, 1)
    y = torch.ones(1, 1)

    batches = [(x, y)] * 2
    model = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(model.weight)

    events = fts.pipe(
        train_events(batches, model, lr=0.1, checkpoints=(1, 2), loss=nn.functional.mse_loss),
        fts.augment(evaluate_on("val", lambda: [(x, y)], evaluate_regression)),
    )
    result = fts.collect_pd(events)

    with torch.inference_mode():
        expected_rmse = torch.mean((model(x) - y) ** 2).sqrt().item()

    assert result["val_rmse"].iloc[-1] == pytest.approx(expected_rmse)


def test_checkpoints_preserve_adam_state_across_blocks_and_streamed_batches():
    rows = torch.arange(16, dtype=torch.float32)
    x = torch.stack((rows, rows.remainder(3)), dim=-1)
    y = rows.remainder(2)[:, None]
    loss = BINARY_OBJECTIVE.loss
    reference, streamed, blocked = [make_seeded_model(nn.Linear, 2, 1, seed=11) for _ in range(3)]

    # Compare both checkpoint sources with one uninterrupted FitStream epoch.
    optimizer = torch.optim.Adam(reference.parameters(), lr=0.01)
    next(fts.epoch_stream((x, y), reference, optimizer, loss, batch_size=4, shuffle=False))
    batches = fts.iter_batches(x, y, batch_size=4, shuffle=False)
    fts.collect(train_events(batches, streamed, lr=0.01, checkpoints=(8, 16), loss=loss))
    blocks = [(x[:8], y[:8]), (x[8:], y[8:])]
    fts.collect(train_blocks(blocks, blocked, lr=0.01, batch_size=4, loss=loss))

    for model in (streamed, blocked):
        torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=0, atol=0)


# Cumulative time on each side of a yielded event


def test_evaluation_time_is_cumulative(monkeypatch):
    ticks = iter((0.0, 2.0, 10.0, 13.0))
    monkeypatch.setattr("paper.training.events.perf_counter", lambda: next(ticks))
    augment = evaluate_on("val", lambda: (), lambda *_: {"logloss": 0.5})

    first = augment({"model": object()})
    second = augment({"model": object()})

    assert first == {"val_logloss": 0.5, "val_seconds": 2.0}
    assert second == {"val_logloss": 0.5, "val_seconds": 5.0}


def test_training_time_is_cumulative_but_excludes_suspension(monkeypatch):
    ticks = iter((0.0, 2.0, 10.0, 13.0))
    monkeypatch.setattr("paper.training.events.perf_counter", lambda: next(ticks))

    batch = (torch.zeros(1, 1, dtype=torch.long), torch.zeros(1))
    events = list(
        train_events(
            [batch, batch],
            SparseLinear(num_features=1, num_fields=1),
            lr=0.1,
            checkpoints=(1, 2),
            loss=BINARY_OBJECTIVE.loss,
        )
    )

    assert [event["train_seconds"] for event in events] == [2.0, 5.0]

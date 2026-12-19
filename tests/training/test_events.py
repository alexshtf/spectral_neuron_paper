"""A checkpoint must describe the model immediately after the requested update.

Pausing to evaluate the model should leave subsequent updates unchanged.
The timing tests distinguish the time spent training from the time spent
evaluating the model while training is paused.
"""

import fitstream as fts
import pytest
import torch
from torch import nn

from paper.models import SparseLinear
from paper.training import (
    BINARY_OBJECTIVE,
    evaluate_on,
    evaluate_regression,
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
    batches = [((torch.zeros(n, 1),), torch.zeros(n, 1)) for n in batch_sizes]

    with pytest.raises(AssertionError, match=message):
        list(
            train_events(
                _FixedBatches(batches),
                nn.Linear(1, 1),
                lr=0.1,
                checkpoints=(3,),
                loss=nn.functional.mse_loss,
            )
        )


def test_training_consumes_each_nested_prefix_once():
    seen: list[int] = []
    calls: list[int] = []

    class RecordingTask:
        @staticmethod
        def train_batches(max_examples: int):
            calls.append(max_examples)
            for batch_start in range(0, max_examples, 2):
                rows = list(range(batch_start, min(batch_start + 2, max_examples)))
                seen.extend(rows)
                yield (
                    (
                        torch.zeros(len(rows), 1, dtype=torch.long),
                        torch.ones(len(rows), 1),
                    ),
                    torch.zeros(len(rows)),
                )

    model = SparseLinear(num_features=1, num_fields=1)
    events = list(
        train_events(
            RecordingTask(),
            model,
            lr=0.1,
            checkpoints=(4, 7),
            loss=BINARY_OBJECTIVE.loss,
        )
    )

    assert calls == [7]
    assert seen == list(range(7))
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

    task = _FixedBatches([((x,), y)] * 2)
    model = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(model.weight)

    events = fts.pipe(
        train_events(task, model, lr=0.1, checkpoints=(1, 2), loss=nn.functional.mse_loss),
        fts.augment(evaluate_on("val", lambda: [((x,), y)], evaluate_regression)),
    )
    result = fts.collect_pd(events)

    with torch.inference_mode():
        expected_rmse = torch.mean((model(x) - y) ** 2).sqrt().item()

    assert result["val_rmse"].iloc[-1] == pytest.approx(expected_rmse)


def test_checkpoint_on_minibatch_boundary_does_not_change_later_training():
    without_intermediate = _trained_parameters((16,))
    with_intermediate = _trained_parameters((8, 16))

    for expected, actual in zip(without_intermediate, with_intermediate, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _trained_parameters(checkpoints):
    rows = torch.arange(16, dtype=torch.float32)
    features = torch.stack((rows, rows.remainder(3)), dim=-1)
    labels = (torch.arange(16) % 2).float()
    batches = [((x,), y) for x, y in zip(features.split(4), labels.split(4), strict=True)]
    with torch.random.fork_rng():
        torch.manual_seed(11)
        model = nn.Sequential(
            nn.Linear(2, 1),
            nn.Flatten(start_dim=-2, end_dim=-1),
        )
    list(
        train_events(
            _FixedBatches(batches),
            model,
            lr=1e-2,
            checkpoints=checkpoints,
            loss=BINARY_OBJECTIVE.loss,
        )
    )
    return tuple(parameter.detach().clone() for parameter in model.parameters())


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

    batch = ((torch.zeros(1, 1, dtype=torch.long),), torch.zeros(1))
    events = list(
        train_events(
            _FixedBatches([batch, batch]),
            SparseLinear(num_features=1, num_fields=1),
            lr=0.1,
            checkpoints=(1, 2),
            loss=BINARY_OBJECTIVE.loss,
        )
    )

    assert [event["train_seconds"] for event in events] == [2.0, 5.0]


class _FixedBatches:
    """A task whose fixed batches can deliberately exceed or fall short of the requested count."""

    def __init__(self, batches):
        self.batches = batches

    def train_batches(self, max_examples):
        return iter(self.batches)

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


def test_only_the_last_checkpoint_can_end_on_a_short_batch():
    validate_checkpoints((4, 8, 11), batch_size=4)
    validate_checkpoints((1,), batch_size=8)


def test_nonterminal_checkpoints_must_align_with_batches():
    with pytest.raises(ValueError, match="nonterminal checkpoints"):
        validate_checkpoints((1, 2, 5), batch_size=4)


def test_checkpoint_metrics_describe_post_update_model():
    x = torch.ones(1, 1)
    y = torch.ones(1, 1)

    class Task:
        @staticmethod
        def train_batches(max_examples: int):
            for _ in range(max_examples):
                yield (x,), y

    model = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(model.weight)

    events = fts.pipe(
        train_events(Task(), model, lr=0.1, checkpoints=(1, 2), loss=nn.functional.mse_loss),
        fts.augment(evaluate_on("val", lambda: [((x,), y)], evaluate_regression)),
    )
    result = fts.collect_pd(events)

    with torch.inference_mode():
        expected_rmse = torch.mean((model(x) - y) ** 2).sqrt().item()

    assert result["val_rmse"].iloc[-1] == pytest.approx(expected_rmse)


def test_binary_models_use_adam_and_sparse_adam():
    optimizers = _adam_optimizers(SparseLinear(3, 1), lr=0.1)

    assert tuple(map(type, optimizers)) == (torch.optim.Adam, torch.optim.SparseAdam)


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
    assert all(
        "train_seconds" in event and event["model"] is model for event in events
    )
    assert all(isinstance(event, fts.Event) for event in events)


@pytest.mark.parametrize(
    ("batch_sizes", "message"),
    [
        ((2,), "reached 2 examples; expected checkpoint 3"),
        ((4,), "reached 4 examples; expected checkpoint 3"),
        ((3, 1), "yielded more than 3 examples"),
    ],
)
def test_trainer_asserts_actual_example_count(batch_sizes, message):
    class InvalidTask:
        @staticmethod
        def train_batches(max_examples: int):
            for size in batch_sizes:
                yield (torch.zeros(size, 1),), torch.zeros(size, 1)

    with pytest.raises(AssertionError, match=message):
        list(
            train_events(
                InvalidTask(),
                nn.Linear(1, 1),
                lr=0.1,
                checkpoints=(3,),
                loss=nn.functional.mse_loss,
            )
        )


def test_checkpoint_on_minibatch_boundary_does_not_change_later_training():
    rows = torch.arange(16, dtype=torch.float32)
    features = torch.stack((rows, rows.remainder(3)), dim=-1)
    labels = (torch.arange(16) % 2).float()

    class DenseTask:
        @staticmethod
        def train_batches(max_examples: int):
            for batch_start in range(0, max_examples, 4):
                batch_stop = min(batch_start + 4, max_examples)
                yield (
                    (features[batch_start:batch_stop],),
                    labels[batch_start:batch_stop],
                )

    def trained_parameters(
        checkpoints: tuple[int, ...],
    ) -> tuple[torch.Tensor, ...]:
        with torch.random.fork_rng():
            torch.manual_seed(11)
            model = nn.Sequential(
                nn.Linear(2, 1),
                nn.Flatten(start_dim=-2, end_dim=-1),
            )
        list(
            train_events(
                DenseTask(),
                model,
                lr=1e-2,
                checkpoints=checkpoints,
                loss=BINARY_OBJECTIVE.loss,
            )
        )
        return tuple(parameter.detach().clone() for parameter in model.parameters())

    without_intermediate = trained_parameters((16,))
    with_intermediate = trained_parameters((8, 16))

    for expected, actual in zip(without_intermediate, with_intermediate, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_training_time_is_cumulative_but_excludes_suspension(monkeypatch):
    ticks = iter((0.0, 2.0, 10.0, 13.0))
    monkeypatch.setattr("paper.training.events.perf_counter", lambda: next(ticks))

    class Task:
        @staticmethod
        def train_batches(max_examples: int):
            for _ in range(max_examples):
                yield (
                    (torch.zeros(1, 1, dtype=torch.long),),
                    torch.zeros(1),
                )

    events = list(
        train_events(
            Task(),
            SparseLinear(num_features=1, num_fields=1),
            lr=0.1,
            checkpoints=(1, 2),
            loss=BINARY_OBJECTIVE.loss,
        )
    )

    assert [event["train_seconds"] for event in events] == [2.0, 5.0]


def test_evaluation_time_is_cumulative(monkeypatch):
    ticks = iter((0.0, 2.0, 10.0, 13.0))
    monkeypatch.setattr("paper.training.events.perf_counter", lambda: next(ticks))
    augment = evaluate_on("val", lambda: (), lambda *_: {"logloss": 0.5})

    first = augment({"model": object()})
    second = augment({"model": object()})

    assert first == {"val_logloss": 0.5, "val_seconds": 2.0}
    assert second == {"val_logloss": 0.5, "val_seconds": 5.0}

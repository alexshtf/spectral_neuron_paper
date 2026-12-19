"""FitStream events at specified numbers of training examples.

With `checkpoints=(100, 300)`, `train_events` pauses after 100 examples,
then processes another 200 with the same model and optimizer state.
Both events reference the same mutable model. Evaluating them after the
iterator is exhausted would therefore measure the final model twice.

We use `fts.augment` to score each model before training resumes and
`fts.best_model` when we need to retain the best state for later use.
"""

from collections.abc import Iterator, Sequence
from itertools import pairwise
from time import perf_counter

import fitstream as fts
import torch
from torch import nn

from .batches import BatchFactory, TrainingTask, predict_batch
from .metrics import Evaluator, Loss


def train_events(
    task: TrainingTask,
    model: nn.Module,
    *,
    lr: float,
    checkpoints: Sequence[int],
    loss: Loss,
) -> Iterator[fts.Event]:
    """Train `model` and yield a FitStream event at each cumulative example count.

    Checkpoints must fall on minibatch boundaries, allowing a short final
    batch. Each event includes the model, the number of optimizer updates
    (`step`), examples processed (`train_size`) and cumulative training time
    (`train_seconds`). The timer excludes evaluation while the iterator is
    suspended.
    """
    optimizers = tuple(_adam_optimizers(model, lr=lr))
    batches = task.train_batches(checkpoints[-1])
    step = seen = 0
    elapsed = 0.0
    for checkpoint in checkpoints:
        model.train()
        start = perf_counter()
        for batch in batches:
            predictions, labels = predict_batch(model, batch)
            model.zero_grad(set_to_none=True)
            loss(predictions, labels).backward()
            for optimizer in optimizers:
                optimizer.step()
            step += 1
            seen += len(labels)
            if seen >= checkpoint:
                break

        elapsed += perf_counter() - start
        assert seen == checkpoint, (
            f"training stream reached {seen} examples; expected checkpoint {checkpoint}"
        )
        yield fts.Event(step=step, train_size=seen, train_seconds=elapsed, model=model)

    assert next(batches, None) is None, f"training stream yielded more than {seen} examples"


def _adam_optimizers(model: nn.Module, *, lr: float) -> Iterator[torch.optim.Optimizer]:
    """Use `SparseAdam` for sparse embedding gradients and `Adam` for dense gradients.

    A sparse spectral neuron needs both optimizers because the intercept
    has a dense gradient. Both updates use the same backward pass.
    """
    sparse = {
        layer.weight
        for layer in model.modules()
        if isinstance(layer, nn.Embedding) and layer.sparse
    }
    # Keep model order within each optimizer.
    dense = [p for p in model.parameters() if p not in sparse]
    if dense:
        yield torch.optim.Adam(dense, lr=lr)
    if sparse:
        yield torch.optim.SparseAdam((p for p in model.parameters() if p in sparse), lr=lr)


def evaluate_on(name: str, batches: BatchFactory, evaluate: Evaluator):
    """Return a FitStream augmenter that scores a fresh pass over a dataset.

    For example, `evaluate_on("val", task.val_batches, evaluate_regression)`
    calls `task.val_batches()` at each checkpoint. It reports the score as
    `val_rmse` and cumulative validation time as `val_seconds`.
    """
    elapsed = 0.0

    def augment(event):
        nonlocal elapsed
        start = perf_counter()
        metrics = evaluate(event["model"], batches())
        elapsed += perf_counter() - start
        return {f"{name}_{key}": value for key, value in metrics.items()} | {
            f"{name}_seconds": elapsed
        }

    return augment


def validate_checkpoints(values: Sequence[int], *, batch_size: int) -> None:
    """Require positive, strictly increasing example counts.

    All checkpoints except the last must be multiples of `batch_size`.
    Splitting an intermediate batch would change the optimizer updates.
    """
    if not values or values[0] <= 0 or any(a >= b for a, b in pairwise(values)):
        raise ValueError("checkpoints must be positive and strictly increasing")
    if any(size % batch_size for size in values[:-1]):
        raise ValueError("nonterminal checkpoints must be divisible by batch_size")

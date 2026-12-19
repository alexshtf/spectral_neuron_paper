"""Train once and observe the live model at exact example budgets.

For checkpoints (100, 300), train_events processes 100 examples, yields,
then processes 200 more with the same optimizer state. Both events refer
to the same mutable model. Use fts.pipe to evaluate it before the stream
advances, or fts.best_model to keep a snapshot for later use.

For fixed evaluation tensors use fts.evaluate. For a split too large to
hold in memory, evaluate_on opens a fresh batch iterator at each check.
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
    """Yield the live model after each cumulative example budget.

    Checkpoints count examples from the start of training. Each must
    fall on a batch boundary, allowing a short final batch. In each event
    step counts optimizer updates, train_size counts examples and
    train_seconds excludes time spent evaluating the suspended stream.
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
    """Route sparse embedding gradients to SparseAdam and dense gradients to Adam.

    A sparse neuron can have both kinds of parameters. Both optimizers
    step after the same backward pass.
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
    """Build a FitStream augmenter for one named split.

    Call the batch factory anew at each checkpoint. Prefix each metric
    with the split name and accumulate evaluation time across checks.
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
    """Only the final budget can stop partway through a minibatch."""
    if not values or values[0] <= 0 or any(a >= b for a, b in pairwise(values)):
        raise ValueError("checkpoints must be positive and strictly increasing")
    if any(size % batch_size for size in values[:-1]):
        raise ValueError("nonterminal checkpoints must be divisible by batch_size")

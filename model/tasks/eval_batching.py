import logging
import time

import torch
import torch.distributed as dist

from dataset.dataset_val import val_collate_fn

logger = logging.getLogger(__name__)
MIB = 1024 ** 2


def _forward(model, batch):
    with torch.no_grad():
        return model(**batch, is_eval=True)


def eval_with_oom_split(model, batch):
    """Retry a failed local batch in smaller pieces, in the same sample order."""
    size = len(batch["custom_prompt"])
    try:
        return _forward(model, batch)
    except torch.cuda.OutOfMemoryError:
        if size == 1:
            raise
    torch.cuda.empty_cache()
    mid = size // 2
    logger.warning("Eval OOM at BS=%d; retrying as %d+%d", size, mid, size - mid)
    return [
        pred
        for start, stop in ((0, mid), (mid, size))
        for pred in eval_with_oom_split(model, {key: value[start:stop] for key, value in batch.items()})
    ]


def select_eval_batch_size(model, loaders, device):
    """Compare equal sets of real validation questions on every participating GPU."""
    device = torch.device("cuda", torch.cuda.current_device())
    sample_count = 12
    rank = dist.get_rank()
    rows = []
    # The probe should not change the object ID permutations in the final eval.
    with torch.random.fork_rng(devices=[]):
        for i in range(sample_count):
            dataset = loaders[i % len(loaders)].dataset
            index = ((2 * i + rank + 1) * len(dataset)) // (2 * sample_count + dist.get_world_size())
            rows.append(dataset[index])

    best_size, best_rate = 1, 0
    baseline = None
    for size in range(1, 9):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        free, _ = torch.cuda.mem_get_info(device)
        allocator_capacity = torch.cuda.memory_reserved(device) + free
        dist.barrier()
        started = time.monotonic()
        predictions = []
        oom = False
        try:
            for start in range(0, sample_count, size):
                batch = val_collate_fn(rows[start:start + size])
                batch = {key: val.to(device) if torch.is_tensor(val) else val for key, val in batch.items()}
                predictions.extend(_forward(model, batch))
                del batch
            torch.cuda.synchronize(device)
        except torch.cuda.OutOfMemoryError:
            oom = True
        seconds = time.monotonic() - started
        headroom = (allocator_capacity - torch.cuda.max_memory_reserved(device)) / MIB
        if size == 1:
            baseline = predictions
        diff = sum(a != b for a, b in zip(predictions, baseline))
        peak_allocated = torch.cuda.max_memory_allocated(device) / MIB
        local = torch.tensor([seconds, -headroom, float(oom), float(diff), peak_allocated], device=device)
        dist.all_reduce(local, op=dist.ReduceOp.MAX)
        seconds, negative_headroom, any_oom, diff, peak_allocated = local.tolist()
        rate = sample_count * dist.get_world_size() / seconds if not any_oom else 0.0
        logger.info("Eval BS probe %d: %.2f QA/s, peak allocated %.0f MiB, min headroom %.0f MiB, OOM=%s, max rank differences vs BS1=%d",
                    size, rate, peak_allocated, -negative_headroom, bool(any_oom), diff)
        if any_oom:
            if size == 1:
                raise RuntimeError("Evaluation probe could not fit BS=1")
            break
        if size > 1 and -negative_headroom < 1024:
            break
        if rate > best_rate:
            best_size, best_rate = size, rate

    torch.cuda.empty_cache()
    logger.info("Selected eval batch size per GPU: %d (%.2f QA/s in probe)", best_size, best_rate)
    return best_size

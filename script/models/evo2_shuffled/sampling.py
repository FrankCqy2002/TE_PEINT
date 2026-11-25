"""Ordinary shuffled epochs over fixed directional pairs, without weighting."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader


class ShuffledSampler:
    """Visit every row once per epoch; reshuffle for the following epoch.

    A standard DataLoader(shuffle=True, drop_last=False) makes each epoch.
    An independently seeded NumPy RNG supplies its generator seed, keeping data
    order separate from model dropout/masking. Materializing only integer row
    batches makes the pending queue exactly restartable, without caching DNA or
    features. The final partial batch is retained; there is no length sorting.
    """

    def __init__(self, dataset, seed, batch_size, bucket_size=None):
        if bucket_size is not None:
            raise ValueError("Ordinary shuffled sampling does not use length bucketing")
        n = len(dataset.rows["train"])
        if n == 0 or batch_size <= 0:
            raise ValueError("Need a nonempty training set and positive batch size")
        self.dataset, self.batch_size = dataset, batch_size
        self.rng = np.random.default_rng(seed)
        self.queue = []
        self.counts = np.zeros(n, dtype=np.int64)

    @property
    def completed_epochs(self):
        return int(self.counts.sum()) // len(self.counts)

    def next(self):
        if not self.queue:
            seed = int(self.rng.integers(0, np.iinfo(np.int64).max))
            loader = DataLoader(range(len(self.counts)), batch_size=self.batch_size,
                                shuffle=True, drop_last=False, num_workers=0,
                                generator=torch.Generator().manual_seed(seed))
            batches = [batch.tolist() for batch in loader]
            self.queue = list(reversed(batches))  # pop() returns batches in order.
        indices = self.queue.pop()
        np.add.at(self.counts, indices, 1)
        return indices

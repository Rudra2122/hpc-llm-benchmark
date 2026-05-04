"""
data.py — Synthetic data with two I/O domain-decomposition strategies:

  sharded  (default / parallel read)
      Every rank independently generates or reads its own shard.
      This is the "collective parallel read" model — no rank 0 bottleneck.

  broadcast
      Rank 0 generates the full dataset and broadcasts each batch to all
      other ranks.  This shows the I/O bottleneck that arises when only
      one process does the reading.  Matches the professor's requirement
      to "evaluate different I/O decisions (reading by one process and
      broadcasting vs collective parallel read)."
"""

import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader, DistributedSampler


class SyntheticTokenDataset(Dataset):
    def __init__(self, num_samples=10000, seq_len=128, vocab_size=5000, seed=1234):
        g = torch.Generator().manual_seed(seed)
        self.data = torch.randint(
            low=0,
            high=vocab_size,
            size=(num_samples, seq_len + 1),
            generator=g,
            dtype=torch.long,
        )

    def __len__(self):
        return self.data.size(0)

    def __getitem__(self, idx):
        x = self.data[idx, :-1]
        y = self.data[idx, 1:]
        return x, y


def build_loader(dataset, batch_size, distributed=False, rank=0, world_size=1):
    """Standard sharded data loader — each rank reads its own partition."""
    sampler = None
    if distributed:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True,
        )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    return loader, sampler


# ---------------------------------------------------------------------------
# Broadcast loader — rank 0 reads, all others receive via dist.broadcast
# ---------------------------------------------------------------------------

class BroadcastLoader:
    """
    Wraps a DataLoader on rank 0.  Other ranks receive batches via
    dist.broadcast.  Measures the communication overhead introduced by
    centralised I/O — the key comparison point against sharded loading.
    """

    def __init__(self, loader, rank, world_size, device):
        self.loader = loader if rank == 0 else None
        self.rank = rank
        self.world_size = world_size
        self.device = device

    def __iter__(self):
        if self.rank == 0:
            for x_cpu, y_cpu in self.loader:
                # broadcast shape metadata first
                shape = torch.tensor(
                    [x_cpu.shape[0], x_cpu.shape[1]], dtype=torch.long
                )
                dist.broadcast(shape, src=0)
                x = x_cpu.to(self.device)
                y = y_cpu.to(self.device)
                dist.broadcast(x, src=0)
                dist.broadcast(y, src=0)
                yield x, y
            # signal end-of-epoch with shape = [-1, -1]
            sentinel = torch.tensor([-1, -1], dtype=torch.long)
            dist.broadcast(sentinel, src=0)
        else:
            while True:
                shape = torch.zeros(2, dtype=torch.long)
                dist.broadcast(shape, src=0)
                if shape[0].item() == -1:
                    break
                B, T = int(shape[0].item()), int(shape[1].item())
                x = torch.zeros(B, T, dtype=torch.long, device=self.device)
                y = torch.zeros(B, T, dtype=torch.long, device=self.device)
                dist.broadcast(x, src=0)
                dist.broadcast(y, src=0)
                yield x, y

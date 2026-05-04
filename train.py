"""
train.py — Distributed GPT Training Benchmark
==============================================

Execution model: Producer-Consumer pipeline
  Producer  → data loading / CPU preprocessing (OpenMP threads)
  Consumer  → GPU forward + backward + optimizer

Domain decomposition: Data parallelism
  The training corpus is partitioned into non-overlapping shards
  (one shard per MPI rank).  Each rank trains on its own shard and
  gradient synchronisation via DDP all-reduce keeps the replicas
  consistent.  This is the "horizontal" domain decomposition strategy.

  Alternative I/O mode (--io_mode broadcast):
  Rank 0 reads the entire dataset and broadcasts each batch to all
  other ranks.  This centralises I/O on one process and lets us
  measure the communication vs. parallel-I/O tradeoff.

Parallelism layers:
  MPI  (ibrun) → one rank per GPU, inter-node gradient all-reduce
  DDP          → PyTorch wrapper that issues NCCL all-reduces
  OpenMP       → CPU preprocessing threads per MPI rank
"""

import os
import time
import argparse
import socket
import torch
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
import queue
import threading

from model_gpt import TinyGPT
from data import SyntheticTokenDataset, build_loader, BroadcastLoader
from dist import (
    init_distributed,
    cleanup_distributed,
    barrier,
    is_main_process,
    get_and_reset_comm_time,
)
from perf import RegionTimer, append_csv
from correctness import perplexity_from_loss


# ---------------------------------------------------------------------------
# Prefetch loader — overlap CPU preprocessing with GPU compute
# Implements the producer-consumer execution model.
# ---------------------------------------------------------------------------

class PrefetchLoader:
    """
    Background thread pre-loads the next batch while the GPU is busy.
    This hides CPU preprocessing latency behind GPU compute.

    With --overlap OFF  → sequential: load → compute → load → compute
    With --overlap ON   → pipelined:  load₀ → [compute₀ ‖ load₁] → ...

    We measure avg step time in both modes to quantify the overlap gain.
    """

    def __init__(self, loader, max_prefetch=4):
        self.loader = loader
        self.q = queue.Queue(maxsize=max_prefetch)
        self.stop_token = object()

    def __iter__(self):
        def worker():
            for batch in self.loader:
                self.q.put(batch)
            self.q.put(self.stop_token)

        t = threading.Thread(target=worker, daemon=True)
        t.start()

        while True:
            item = self.q.get()
            if item is self.stop_token:
                break
            yield item


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def print_env(info, device):
    print("=" * 80)
    print(f"[ENV] hostname        : {info['hostname']}")
    print(f"[ENV] rank            : {info['rank']} / {info['world_size']}")
    print(f"[ENV] local_rank      : {info['local_rank']}")
    print(f"[ENV] CUDA available  : {torch.cuda.is_available()}")
    print(f"[ENV] CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}")
    print(f"[ENV] SLURM_JOB_ID   : {os.environ.get('SLURM_JOB_ID', 'unset')}")
    print(f"[ENV] OMP_NUM_THREADS : {os.environ.get('OMP_NUM_THREADS', 'unset')}")
    print(f"[ENV] device          : {device}")
    if torch.cuda.is_available():
        print(f"[ENV] GPU name        : {torch.cuda.get_device_name(device)}")
    print("=" * 80, flush=True)


def maybe_import_omp():
    try:
        import omp_preprocess
        return omp_preprocess
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def run(args):
    info = init_distributed()

    # ---- device selection ----
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{info['local_rank']}")
        torch.cuda.set_device(device)
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    if is_main_process():
        print_env(info, device)

    # ---- reproducibility ----
    torch.manual_seed(args.seed + info["rank"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + info["rank"])

    # ---- dataset ----
    # Same seed → identical data on all ranks; DistributedSampler then
    # slices each rank to a non-overlapping shard (domain decomposition).
    dataset = SyntheticTokenDataset(
        num_samples=args.num_samples,
        seq_len=args.seq_len,
        vocab_size=args.vocab_size,
        seed=args.seed,
    )

    # ---- I/O mode: sharded (parallel) vs broadcast (centralised) ----
    if args.io_mode == "broadcast" and info["distributed"]:
        # Build a full loader on rank 0 only; other ranks get nothing local.
        if info["rank"] == 0:
            base_loader, _ = build_loader(
                dataset,
                batch_size=args.batch_size,
                distributed=False,
            )
        else:
            base_loader = None
        loader = BroadcastLoader(
            base_loader, info["rank"], info["world_size"], device
        )
        sampler = None
    else:
        # Default: sharded parallel I/O — every rank reads its own shard.
        loader, sampler = build_loader(
            dataset,
            batch_size=args.batch_size,
            distributed=info["distributed"],
            rank=info["rank"],
            world_size=info["world_size"],
        )

    # ---- model ----
    model = TinyGPT(
        vocab_size=args.vocab_size,
        block_size=args.seq_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
    ).to(device)

    if info["distributed"] and device.type == "cuda":
        # DDP issues an NCCL all-reduce for every gradient bucket at the
        # end of backward.  The overlap of gradient comms with backward
        # computation is DDP's main latency-hiding mechanism.
        model = DDP(model, device_ids=[info["local_rank"]])
    elif info["distributed"]:
        model = DDP(model)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    timer = RegionTimer()
    omp_mod = maybe_import_omp()

    # ---- optional producer-consumer overlap ----
    if args.overlap and args.io_mode != "broadcast":
        active_loader = PrefetchLoader(loader)
    else:
        active_loader = loader

    losses = []
    global_step = 0
    start_total = time.perf_counter()

    # ---- training loop ----
    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)

        for batch in active_loader:
            if global_step >= args.max_steps:
                break

            # Unpack — BroadcastLoader may already return GPU tensors
            if isinstance(batch, (list, tuple)):
                x_cpu, y_cpu = batch
            else:
                raise ValueError("Unexpected batch type")

            # -- CPU preprocessing (OpenMP) --
            timer.start("preprocess")
            if omp_mod is not None and args.use_omp_preprocess:
                if x_cpu.device.type == "cpu":
                    x_cpu = omp_mod.shift_tokens(x_cpu, 1)
            timer.stop("preprocess")

            # -- Host → Device transfer --
            timer.start("h2d")
            if x_cpu.device.type != device.type:
                x = x_cpu.to(device, non_blocking=True)
                y = y_cpu.to(device, non_blocking=True)
            else:
                x, y = x_cpu, y_cpu
            timer.stop("h2d")

            optimizer.zero_grad(set_to_none=True)

            # -- Forward pass (compute) --
            timer.start("forward")
            logits, loss = model(x, y)
            timer.stop("forward")

            # -- Backward pass + DDP gradient all-reduce --
            # NOTE: DDP overlaps gradient communication with backward
            # computation by default.  The "backward" timer therefore
            # includes hidden communication time.  We additionally
            # measure a separate explicit all-reduce in dist.py for the
            # overhead breakdown table.
            timer.start("backward")
            loss.backward()
            timer.stop("backward")

            # -- Optimizer step --
            timer.start("optimizer")
            optimizer.step()
            timer.stop("optimizer")

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            loss_val = float(loss.detach().item())
            losses.append(loss_val)

            if is_main_process() and global_step % args.log_interval == 0:
                ppl = perplexity_from_loss(loss_val)
                mem = (
                    torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    if torch.cuda.is_available()
                    else 0.0
                )
                omp_threads = (
                    omp_mod.omp_thread_count() if omp_mod else int(
                        os.environ.get("OMP_NUM_THREADS", 1)
                    )
                )
                print(
                    f"step={global_step:4d}  loss={loss_val:.4f}  "
                    f"ppl={ppl:.2f}  gpu_mem_gb={mem:.3f}  "
                    f"omp_threads={omp_threads}",
                    flush=True,
                )

            global_step += 1

        if global_step >= args.max_steps:
            break

    # ---- metrics ----
    total_time = time.perf_counter() - start_total
    avg_step_time = total_time / max(global_step, 1)
    # Global throughput accounts for all ranks (data parallelism)
    tokens_per_step = args.batch_size * args.seq_len * info["world_size"]
    tokens_per_sec = tokens_per_step / avg_step_time
    comm_time = get_and_reset_comm_time()

    if is_main_process():
        os.makedirs("results", exist_ok=True)

        # ---- timing breakdown (compute / comm / I-O / preprocess) ----
        breakdown = timer.snapshot()
        forward_sec  = breakdown.get("forward", 0.0)
        backward_sec = breakdown.get("backward", 0.0)
        optimizer_sec= breakdown.get("optimizer", 0.0)
        preprocess_sec = breakdown.get("preprocess", 0.0)
        h2d_sec      = breakdown.get("h2d", 0.0)

        # Estimated communication overhead = DDP hidden allreduce
        # (backward_sec contains both compute and overlapped comm).
        # comm_time above captures explicit allreduces only; the DDP
        # fraction is reported as a comment in the CSV.
        compute_sec = forward_sec + optimizer_sec
        io_sec      = preprocess_sec + h2d_sec

        mem_gb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            if torch.cuda.is_available()
            else 0.0
        )

        omp_threads_actual = (
            omp_mod.omp_thread_count() if omp_mod else int(
                os.environ.get("OMP_NUM_THREADS", 1)
            )
        )

        row = {
            # --- identity ---
            "hostname"           : socket.gethostname(),
            "world_size"         : info["world_size"],
            "nodes"              : int(os.environ.get("SLURM_NNODES", 1)),
            "gpus_used"          : info["world_size"],
            # --- config ---
            "batch_size_per_rank": args.batch_size,
            "global_batch_size"  : args.batch_size * info["world_size"],
            "seq_len"            : args.seq_len,
            "d_model"            : args.d_model,
            "n_heads"            : args.n_heads,
            "n_layers"           : args.n_layers,
            "max_steps"          : global_step,
            # --- performance ---
            "avg_step_time_sec"  : round(avg_step_time, 6),
            "total_time_sec"     : round(total_time, 3),
            "tokens_per_sec"     : round(tokens_per_sec, 1),
            # --- overhead breakdown ---
            "compute_sec"        : round(compute_sec, 4),
            "backward_sec"       : round(backward_sec, 4),
            "comm_explicit_sec"  : round(comm_time, 4),
            "io_sec"             : round(io_sec, 4),
            "preprocess_sec"     : round(preprocess_sec, 4),
            "h2d_sec"            : round(h2d_sec, 4),
            # --- correctness ---
            "final_loss"         : round(losses[-1], 6) if losses else None,
            "final_ppl"          : round(perplexity_from_loss(losses[-1]), 4) if losses else None,
            # --- execution model flags ---
            "overlap"            : int(args.overlap),
            "io_mode"            : args.io_mode,
            "use_omp_preprocess" : int(args.use_omp_preprocess),
            "omp_threads_env"    : os.environ.get("OMP_NUM_THREADS", "unset"),
            "omp_threads_actual" : omp_threads_actual,
            "device"             : device.type,
            "max_gpu_mem_gb"     : round(mem_gb, 3),
        }
        append_csv("results/results.csv", row)

        # Separate detailed timing breakdown CSV
        timing_row = {
            "world_size"     : info["world_size"],
            "io_mode"        : args.io_mode,
            "overlap"        : int(args.overlap),
            "steps"          : global_step,
            "forward_sec"    : round(forward_sec, 4),
            "backward_sec"   : round(backward_sec, 4),
            "optimizer_sec"  : round(optimizer_sec, 4),
            "compute_sec"    : round(compute_sec, 4),
            "comm_explicit_sec": round(comm_time, 4),
            "preprocess_sec" : round(preprocess_sec, 4),
            "h2d_sec"        : round(h2d_sec, 4),
            "io_sec"         : round(io_sec, 4),
            "total_sec"      : round(total_time, 3),
        }
        append_csv("results/timing_breakdown.csv", timing_row)

        print("\n[RESULT] Summary:")
        print(f"  world_size       = {info['world_size']}")
        print(f"  io_mode          = {args.io_mode}")
        print(f"  overlap          = {args.overlap}")
        print(f"  avg_step_time    = {avg_step_time:.4f} s")
        print(f"  tokens/sec       = {tokens_per_sec:,.0f}")
        print(f"  final_loss       = {losses[-1]:.4f}" if losses else "  no steps run")
        print(f"  Overhead breakdown:")
        print(f"    compute        = {compute_sec:.4f} s")
        print(f"    backward+comm  = {backward_sec:.4f} s")
        print(f"    I/O (preproc+h2d) = {io_sec:.4f} s")
        print(f"    explicit_comm  = {comm_time:.4f} s")

    barrier()
    cleanup_distributed()


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Distributed GPT training benchmark — Lonestar6"
    )
    p.add_argument("--epochs",       type=int,   default=1)
    p.add_argument("--max_steps",    type=int,   default=50)
    p.add_argument("--batch_size",   type=int,   default=16)
    p.add_argument("--seq_len",      type=int,   default=128)
    p.add_argument("--vocab_size",   type=int,   default=5000)
    p.add_argument("--num_samples",  type=int,   default=10000)
    p.add_argument("--d_model",      type=int,   default=256)
    p.add_argument("--n_heads",      type=int,   default=4)
    p.add_argument("--n_layers",     type=int,   default=4)
    p.add_argument("--lr",           type=float, default=3e-4)
    p.add_argument("--seed",         type=int,   default=1234)
    p.add_argument("--log_interval", type=int,   default=5)
    p.add_argument("--use_omp_preprocess", action="store_true",
                   help="Enable OpenMP CPU preprocessing extension")
    p.add_argument("--overlap",      action="store_true",
                   help="Enable producer-consumer prefetch overlap")
    p.add_argument("--io_mode",      choices=["sharded", "broadcast"],
                   default="sharded",
                   help="sharded=parallel read (default); broadcast=rank0 reads+sends")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)

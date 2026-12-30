"""Single-process or torchrun training for the two CLING datasets."""

import argparse
import os
from pathlib import Path

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from cling.datasets import load_training_records
from psd2.config import get_cfg
from psd2.data.mappers import CuhksysuTBPSMapper, PrwTBPSMapper
from psd2.modeling import build_model
from psd2.utils.env import seed_all_rng
from psd2.utils.events import EventStorage


class Scenes(Dataset):
    def __init__(self, dataset, root, cfg):
        self.records = load_training_records(dataset, root)
        self.mapper = (PrwTBPSMapper if dataset == "prw" else CuhksysuTBPSMapper)(cfg)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.mapper(self.records[index])


def train(args, cfg, rank, world):
    seed_all_rng(args.seed + rank)
    solver = cfg.SOLVER
    if solver.OPTIM != "AdamW" or solver.MAX_ITER <= 0 or solver.IMS_PER_BATCH % world:
        raise ValueError("Use AdamW, a positive iteration budget and a global batch divisible by world size.")
    output = Path(args.output or f"runs/{args.dataset}_{args.seed}") / "model_final.pth"
    if not args.check and output.exists():
        raise FileExistsError(f"Choose a new --output directory to preserve {output}")
    data = Scenes(args.dataset, args.data_root, cfg)
    sampler = DistributedSampler(data, num_replicas=world, rank=rank, seed=args.seed)
    loader = DataLoader(data, batch_size=solver.IMS_PER_BATCH // world, sampler=sampler,
                        num_workers=args.workers, collate_fn=list, drop_last=True,
                        pin_memory=cfg.MODEL.DEVICE == "cuda", persistent_workers=args.workers > 0)
    if not len(loader):
        raise ValueError("Training data must contain at least one complete batch.")
    model = build_model(cfg).train()
    runner = model
    if world > 1:
        devices = [torch.cuda.current_device()] if cfg.MODEL.DEVICE == "cuda" else None
        # Some ranks may lack eligible queries. Each rank keeps its local OIM memory.
        runner = DistributedDataParallel(model, device_ids=devices, find_unused_parameters=True,
                                         broadcast_buffers=False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=solver.BASE_LR, weight_decay=solver.WEIGHT_DECAY)
    steps = 1 if args.check else solver.MAX_ITER
    if rank == 0:
        print(f"{args.dataset}  images={len(data)}  world={world}  global_batch={solver.IMS_PER_BATCH}"
              f"  AdamW lr={solver.BASE_LR}  steps={steps}/{solver.MAX_ITER}", flush=True)
    with EventStorage(0) as storage:
        for step in range(steps):
            if step % len(loader) == 0:
                sampler.set_epoch(step // len(loader))
                iterator = iter(loader)
            optimizer.zero_grad(set_to_none=True)
            losses = runner(next(iterator))
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step + 1}")
            loss.backward()
            if args.check:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
            optimizer.step()
            storage.step()
            if step % 100 == 0 or step + 1 == steps:
                values = torch.stack([losses[k].detach() for k in sorted(losses)])
                if world > 1:
                    dist.all_reduce(values)
                    values /= world
                if rank == 0:
                    print(step + 1, dict(zip(sorted(losses), values.tolist())), flush=True)
    if rank == 0 and not args.check:
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "seed": args.seed, "dataset": args.dataset,
                    "iterations": steps, "config": cfg.dump()}, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["prw", "cuhk"])
    parser.add_argument("--data-root", default=os.getenv("CLING_DATA_ROOT", "Data"))
    parser.add_argument("--output")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--check", action="store_true", help="One batch with gradient checks, no checkpoint")
    args = parser.parse_args()
    cfg = get_cfg()
    cfg.merge_from_file(str(Path(__file__).resolve().parent / "configs" / f"{args.dataset}.yaml"))
    cfg.MODEL.DEVICE = args.device
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1:
        if args.device == "cuda":
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl" if args.device == "cuda" else "gloo")
    try:
        train(args, cfg, dist.get_rank() if world > 1 else 0, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

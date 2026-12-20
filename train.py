#!/usr/bin/env python3
"""TESS-SAM training on RefCOCO/+/g, with AMP and optional torchrun DDP."""

import argparse
import json
import math
import os
import random
import sys
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from tqdm import tqdm
from transformers import AutoTokenizer

from model.configuration_tess import TessConfig
from model.tess_sam import TessSamModel
from utils.dataset import TrainDataset, ValDataset, collate_fn
from utils.utils import dict_to_cuda


# Explicit constructor kwargs are needed: some switches are not read from config
# by TessSamModel.__init__. Persist their effective values for eval and resume.
MODEL_DEFAULTS = {
    "freeze_mm_extractor": True,
    "train_full_beit_encoder": False,
    "unfreeze_beit_last_n": 0,
    "unfreeze_sam_last_n": 0,
    "train_mask_decoder": True,
    "train_prompt_encoder": True,
    "prompt_use_hnrcl_text": True,
    "prompt_hnrcl_detach": False,
    "use_msc_mask_prompt": False,
    "use_msc_loss": False,
    "msc_loss_weight": 1.0,
    "msc_use_text_slot_init": True,
    "msc_multi_scale": False,
    "msc_ms_num_scales": 3,
    "msc_ms_fuse": "weighted",
    "msc_ms_text_weighted": True,
    "msc_num_slots": 4,
    "sces_use_spatial": True,
    "sces_use_channel": True,
    "text_tail_pooling": "mean",
    "hnrcl_dim": 256,
    "hnrcl_loss_weight": 0.0,
    "hnrcl_dynamic_reweight": True,
    "hnrcl_weight_detach": True,
    "hnrcl_weight_smooth": 0.0,
    "hnrcl_hard_warmup_epochs": 0.0,
    "hnrcl_tau_start": 2.0,
    "hnrcl_tau_end": 10.0,
    "hnrcl_tau_warmup_epochs": 0.0,
    "bce_loss_weight": 1.0,
    "dice_loss_weight": 1.0,
    "sam_batch_image_encoder": False,
    "sam_disable_empty_cache": False,
}
VAL_SPLITS = (
    "refcoco|unc|val", "refcoco|unc|testA", "refcoco|unc|testB",
    "refcoco+|unc|val", "refcoco+|unc|testA", "refcoco+|unc|testB",
    "refcocog|umd|val", "refcocog|umd|test",
)
LOSS_KEYS = ("loss", "mask_loss", "mask_bce_loss", "mask_dice_loss",
             "msc_loss", "msc_bce_loss", "msc_dice_loss", "hnrcl_loss")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", help="Pretrained local checkpoint or Hugging Face model ID")
    parser.add_argument("--resume", default="", help="Saved epoch directory or its train_state.pt")
    parser.add_argument("--output_dir", default="./checkpoints")
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--precision", default="fp16", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--start_epoch", type=int, default=0,
                        help="Completed epochs for a weights-only checkpoint; resets optimizer/scheduler")
    parser.add_argument("--steps_per_epoch", type=int, default=15000,
                        help="Microbatches per rank per epoch, before gradient accumulation")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--persistent_workers", action="store_true")
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--grad_accum_steps", type=int, default=2)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--save_every_epoch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_classes_per_sample", type=int, default=0,
                        help="Expressions per image: 0 uses all (default); positive values impose a cap")
    parser.add_argument("--refer_seg_data", default="refcoco||refcoco+||refcocog")
    parser.add_argument("--val_dataset", default=VAL_SPLITS[0], choices=VAL_SPLITS)
    parser.add_argument("--eval_batch_size", type=int, default=1)
    parser.add_argument("--eval_every_epoch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no_eval_every_epoch", dest="eval_every_epoch", action="store_false")
    parser.add_argument("--periodic_eval_every", type=int, default=0,
                        help="Evaluate all requested splits every N epochs; 0 disables")
    parser.add_argument("--periodic_eval_datasets", default="||".join(VAL_SPLITS))
    parser.add_argument("--ignore_mismatched_sizes", action="store_true",
                        help="Explicitly allow reinitializing incompatible pretrained tensors (not resume)")
    for key, default in MODEL_DEFAULTS.items():
        cli_key = {"use_msc_mask_prompt": "msc_mask_prompt", "use_msc_loss": "msc_loss"}.get(key, key)
        options = ["--" + cli_key.replace("_", "-"), "--" + cli_key]
        kwargs = {"dest": key, "default": None,
                  "help": f"Override checkpoint {key}; fallback: {default}"}
        if isinstance(default, bool):
            kwargs["action"] = argparse.BooleanOptionalAction
        else:
            kwargs["type"] = type(default)
        if key == "text_tail_pooling":
            kwargs["choices"] = ["mean", "attn", "fuse"]
        elif key == "msc_ms_fuse":
            kwargs["choices"] = ["weighted", "concat_conv"]
        parser.add_argument(*options, **kwargs)
    args = parser.parse_args(argv)
    if not args.version and not args.resume:
        parser.error("--version or --resume is required")
    for key in ("epochs", "steps_per_epoch", "batch_size", "eval_batch_size", "image_size",
                "grad_accum_steps", "save_every_epoch", "prefetch_factor"):
        if getattr(args, key) < 1:
            parser.error(f"--{key} must be positive")
    if args.num_classes_per_sample < 0:
        parser.error("--num_classes_per_sample must be nonnegative (0 uses all expressions)")
    if args.num_workers < 0 or args.warmup_steps < 0 or args.periodic_eval_every < 0:
        parser.error("num_workers, warmup_steps and periodic_eval_every must be nonnegative")
    if args.lr <= 0 or args.weight_decay < 0 or args.max_grad_norm <= 0:
        parser.error("lr/max_grad_norm must be positive and weight_decay nonnegative")
    if args.resume and args.ignore_mismatched_sizes:
        parser.error("--ignore_mismatched_sizes cannot be used with --resume")
    if args.start_epoch < 0 or args.start_epoch >= args.epochs:
        parser.error("--start_epoch must be in [0, epochs)")
    if args.resume and args.start_epoch:
        parser.error("--start_epoch is for --version checkpoints without train_state.pt")
    for name in args.periodic_eval_datasets.split("||"):
        if name not in VAL_SPLITS:
            parser.error(f"Unsupported evaluation split: {name}")
    return args


def resolve_pretrained_path(version):
    """Accept a checkpoint directory, model ID, or HF cache repository root."""
    root = Path(version).expanduser()
    if root.is_dir() and not (root / "config.json").is_file():
        ref = root / "refs/main"
        if ref.is_file():
            snapshot = root / "snapshots" / ref.read_text().strip()
            if (snapshot / "config.json").is_file():
                return str(snapshot)
        candidates = list(root.glob("snapshots/*/config.json"))
        if candidates:
            return str(max(candidates, key=lambda p: p.stat().st_mtime).parent)
    return str(root) if root.exists() else version


def renamed_key(key):
    """Names used by evfsam-29, including the non-prefix prompt names."""
    return (key.replace("ganet_single_branch", "msc").replace("ganet", "msc")
            .replace("tccl", "hnrcl").replace("cosine_gate", "sces_gate"))


def recorded_model_options(path):
    """Recover constructor switches omitted from older checkpoint configs."""
    args_file = Path(path) / "args.json"
    if not args_file.is_file():
        return {}
    record = json.loads(args_file.read_text())
    values = record.get("args", record)
    if isinstance(values, dict) and "argv" not in values:
        return {key: values[key] for key in MODEL_DEFAULTS if key in values}
    tokens = values.get("argv", []) if isinstance(values, dict) else []
    found = {}
    for key, default in MODEL_DEFAULTS.items():
        cli_key = {"use_msc_mask_prompt": "msc_mask_prompt", "use_msc_loss": "msc_loss"}.get(key, key)
        names = (key, cli_key)
        for index, token in enumerate(tokens):
            if not token.startswith("--"):
                continue
            option = token[2:].replace("-", "_")
            if isinstance(default, bool):
                if option in names:
                    found[key] = True
                elif option.startswith("no_") and option[3:] in names:
                    found[key] = False
            elif option in names and index + 1 < len(tokens):
                found[key] = type(default)(tokens[index + 1])
    return found


def model_options(config, args, recorded=None):
    recorded = recorded or {}
    options = {}
    for key, default in MODEL_DEFAULTS.items():
        value = getattr(args, key)
        options[key] = (getattr(config, key, recorded.get(key, default))
                        if value is None else value)
    if options["use_msc_loss"] and not options["use_msc_mask_prompt"]:
        raise ValueError("--msc-loss requires --msc-mask-prompt")
    if options["train_full_beit_encoder"] and options["unfreeze_beit_last_n"] > 0:
        raise ValueError("Full BEiT training and last-N BEiT training are mutually exclusive")
    if options["msc_multi_scale"] and options["msc_ms_num_scales"] != 3:
        raise ValueError("MSC multi-scale requires exactly three scales")
    for key in ("msc_num_slots", "hnrcl_dim"):
        if options[key] < 1:
            raise ValueError(f"{key} must be positive")
    for key in ("unfreeze_beit_last_n", "unfreeze_sam_last_n", "msc_loss_weight", "hnrcl_loss_weight",
                "bce_loss_weight", "dice_loss_weight", "hnrcl_hard_warmup_epochs", "hnrcl_tau_warmup_epochs"):
        if options[key] < 0:
            raise ValueError(f"{key} must be nonnegative")
    if not 0 <= options["hnrcl_weight_smooth"] <= 1:
        raise ValueError("hnrcl_weight_smooth must be in [0, 1]")
    return options


def load_model(path, args):
    raw_config, _ = TessConfig.get_config_dict(path)
    legacy = raw_config.get("model_type") == "evf"
    config = TessConfig.from_dict({renamed_key(k): v for k, v in raw_config.items()})
    config.model_type = "tess"
    config.architectures = ["TessSamModel"]
    options = model_options(config, args, recorded_model_options(path))
    kwargs = {}
    if legacy:
        # Legacy checkpoints have a single .bin file. New TESS checkpoints can
        # also use the normal HF sharded/safetensors loading path.
        from transformers.utils.hub import cached_file
        weights = torch.load(cached_file(path, "pytorch_model.bin"), map_location="cpu", weights_only=True)
        weights = weights.get("state_dict", weights)
        kwargs["state_dict"] = {renamed_key(k): v for k, v in weights.items()}
    # Disable HF's fast initialization: newly added modules have custom torch
    # initialization and this model does not implement HF _init_weights.
    model, info = TessSamModel.from_pretrained(
        path, config=config, torch_dtype=torch.float32, low_cpu_mem_usage=False,
        _fast_init=False, output_loading_info=True,
        ignore_mismatched_sizes=args.ignore_mismatched_sizes, **options, **kwargs,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys"):
        if info[key]:
            print(f"[Load] {key}: {info[key]}")
    if (info["unexpected_keys"] and not args.ignore_mismatched_sizes) or (
        args.resume and (info["missing_keys"] or info["mismatched_keys"])
    ):
        raise ValueError("Checkpoint does not match the requested model; see loading details above")
    for key, value in options.items():
        setattr(model.config, key, value)
    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="right", use_fast=False)
    return tokenizer, model


def build_scheduler(optimizer, total_steps, warmup_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def amp_context(precision, device_type="cuda"):
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision)
    return torch.amp.autocast(device_type, dtype=dtype) if dtype else nullcontext()


def accumulation_window(step, num_steps, accum_steps):
    """Normalize the final partial accumulation group by its actual size."""
    start = (step // accum_steps) * accum_steps
    size = min(accum_steps, num_steps - start)
    return size, step + 1 == start + size


def optimizer_update(optimizer, scheduler, scaler, parameters, max_grad_norm):
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
    old_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    updated = scaler.get_scale() >= old_scale
    if updated:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return updated


def make_loader(dataset, args, tokenizer, sampler=None, training=False):
    return DataLoader(
        dataset, batch_size=args.batch_size if training else args.eval_batch_size,
        sampler=sampler, shuffle=training and sampler is None,
        num_workers=args.num_workers, pin_memory=True, drop_last=training,
        persistent_workers=training and args.persistent_workers and args.num_workers > 0,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        collate_fn=partial(collate_fn, tokenizer=tokenizer),
    )


@torch.no_grad()
def validate_epoch(loader, model, args):
    # Evaluate the unwrapped module: ranks may have different numbers of batches.
    # No DDP forward collectives, and no DistributedSampler padding duplicates.
    was_training = model.training
    model.eval()
    totals = torch.zeros(4, device=next(model.parameters()).device, dtype=torch.float64)
    try:
        for batch in loader:
            batch = dict_to_cuda(batch)
            with amp_context(args.precision):
                output = model(**batch)
            for logits, targets in zip(output["pred_masks"], output["gt_masks"]):
                valid = targets != 255
                pred = (logits > 0) & valid
                target = (targets > 0) & valid
                intersection = (pred & target).flatten(1).sum(1).double()
                union = (pred | target).flatten(1).sum(1).double()
                totals[0] += intersection.sum()
                totals[1] += union.sum()
                totals[2] += torch.where(union > 0, intersection / union.clamp_min(1), 1.0).sum()
                totals[3] += len(targets)
        if dist.is_initialized():
            dist.all_reduce(totals)
        if totals[3] == 0:
            raise ValueError("Validation split contains no masks")
        return (totals[2] / totals[3]).item(), (totals[0] / totals[1].clamp_min(1)).item()
    finally:
        model.train(was_training)


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])


def save_checkpoint(directory, model, tokenizer, optimizer, scheduler, scaler,
                    epoch, global_step, args):
    rng_states = [capture_rng()]
    if dist.is_initialized():
        rng_states = [None] * dist.get_world_size()
        dist.all_gather_object(rng_states, capture_rng())
    if not dist.is_initialized() or dist.get_rank() == 0:
        directory.mkdir(parents=True, exist_ok=True)
        # Existing eval/inference.from_checkpoint expects a single PyTorch bin.
        model.save_pretrained(directory, safe_serialization=False, max_shard_size="100GB")
        tokenizer.save_pretrained(directory)
        torch.save({
            "epoch": epoch, "global_step": global_step,
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "rng_states": rng_states, "args": vars(args),
            "parameter_names": [name for name, p in model.named_parameters() if p.requires_grad],
        }, directory / "train_state.pt")
        print(f"[Saved] {directory}", flush=True)
    if dist.is_initialized():
        dist.barrier()


def run(args, rank, world_size, local_rank):
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        (output_dir / "args.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    resume_file = None
    if args.resume:
        resume_file = Path(args.resume).expanduser().resolve()
        if resume_file.is_dir():
            resume_file /= "train_state.pt"
        if not resume_file.is_file():
            raise FileNotFoundError(resume_file)
        pretrained_path = str(resume_file.parent)
    else:
        pretrained_path = resolve_pretrained_path(args.version)
    tokenizer, module = load_model(pretrained_path, args)
    module.cuda()
    module.train()
    model = module
    if world_size > 1:
        # Prompt/MSC/HNRCL and SAM IoU-head parameters can be unused on a step.
        model = DDP(module, device_ids=[local_rank], find_unused_parameters=True)
    parameters = [p for p in module.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    dataset = TrainDataset(
        args.dataset_dir, args.steps_per_epoch * args.batch_size * world_size,
        args.image_size, args.num_classes_per_sample, args.refer_seg_data,
        audit_path=output_dir / "image_disjoint_audit.json" if rank == 0 else None,
    )
    sampler = DistributedSampler(dataset, seed=args.seed) if world_size > 1 else None
    train_loader = make_loader(dataset, args, tokenizer, sampler, training=True)
    scheduler = build_scheduler(optimizer, (args.epochs - args.start_epoch) * math.ceil(len(train_loader) / args.grad_accum_steps),
                                args.warmup_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16")
    start_epoch, global_step = args.start_epoch, 0
    if resume_file:
        # Training states contain Python/NumPy RNG state in addition to tensors.
        state = torch.load(resume_file, map_location="cpu", weights_only=False)
        names = [name for name, p in module.named_parameters() if p.requires_grad]
        if state.get("parameter_names") != names:
            raise ValueError("Resume requires the same trainable parameters as the saved run")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if state.get("scaler") and scaler.is_enabled():
            scaler.load_state_dict(state["scaler"])
        start_epoch, global_step = state["epoch"], state["global_step"]
        if start_epoch >= args.epochs:
            raise ValueError("--epochs must exceed the number of completed checkpoint epochs")
        rng_states = state.get("rng_states", [])
        if len(rng_states) == world_size:
            restore_rng(rng_states[rank])
        if rank == 0:
            print(f"[Resume] {pretrained_path}, epoch={start_epoch}, updates={global_step}")
    if rank == 0:
        print(f"[Train] trainable={sum(p.numel() for p in parameters):,}, "
              f"effective_batch_size={args.batch_size * world_size * args.grad_accum_steps}")
    val_loaders = {}

    def evaluate(name):
        if name not in val_loaders:
            val_dataset = ValDataset(args.dataset_dir, name, args.image_size)
            subset = Subset(val_dataset, range(rank, len(val_dataset), world_size))
            val_loaders[name] = make_loader(subset, args, tokenizer)
        return validate_epoch(val_loaders[name], module, args)

    for epoch in range(start_epoch, args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        skipped_updates = 0
        totals = torch.zeros(len(LOSS_KEYS) + 1, device="cuda", dtype=torch.float64)
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}", disable=rank != 0)
        for step, batch in enumerate(pbar):
            batch = dict_to_cuda(batch)
            batch["hnrcl_epoch_progress"] = epoch + step / len(train_loader)
            # FP32 inputs/master weights; autocast handles supported operations.
            window, update = accumulation_window(step, len(train_loader), args.grad_accum_steps)
            sync = model.no_sync() if isinstance(model, DDP) and not update else nullcontext()
            with sync:
                with amp_context(args.precision):
                    result = model(**batch)
                    loss = result["loss"] / window
                scaler.scale(loss).backward()
            for i, key in enumerate(LOSS_KEYS):
                totals[i] += result[key].detach().double()
            totals[-1] += 1
            if update:
                updated = optimizer_update(optimizer, scheduler, scaler, parameters, args.max_grad_norm)
                global_step += int(updated)
                skipped_updates += int(not updated)
            if rank == 0 and (step + 1) % 50 == 0:
                pbar.set_postfix(loss=f"{(totals[0] / totals[-1]).item():.4f}")
        if dist.is_initialized():
            dist.all_reduce(totals)
        summary = {key: (totals[i] / totals[-1]).item() for i, key in enumerate(LOSS_KEYS)}
        eval_names = [args.val_dataset] if args.eval_every_epoch else []
        if args.periodic_eval_every and (epoch + 1) % args.periodic_eval_every == 0:
            eval_names.extend(args.periodic_eval_datasets.split("||"))
        eval_results = {}
        for name in dict.fromkeys(eval_names):
            giou, ciou = evaluate(name)
            eval_results[name] = {"gIoU": giou, "cIoU": ciou}
            if rank == 0:
                print(f"[Eval] {name}: gIoU={giou:.4f}, cIoU={ciou:.4f}", flush=True)
        if rank == 0:
            record = {"epoch": epoch + 1, "global_step": global_step, **summary,
                      "skipped_updates": skipped_updates, "amp_scale": scaler.get_scale(),
                      "lr": optimizer.param_groups[0]["lr"], "eval": eval_results}
            print(json.dumps(record), flush=True)
            with (output_dir / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
        if (epoch + 1) % args.save_every_epoch == 0 or epoch + 1 == args.epochs:
            save_checkpoint(output_dir / f"epoch-{epoch + 1}", module, tokenizer, optimizer,
                            scheduler, scaler, epoch + 1, global_step, args)


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support bf16; select fp16 or fp32")
    if world_size > 1:
        dist.init_process_group("nccl", init_method="env://")
    try:
        run(args, rank, world_size, local_rank)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1:])

#!/usr/bin/env python3
"""Distributed eval entry (torchrun). Prefer scripts/eval_refcoco.py for single-GPU."""

import argparse
import os
import sys
from functools import partial

import torch
import tqdm
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from model.segment_anything.utils.transforms import ResizeLongestSide
from model.tess_sam import TessSamModel
from utils.dataset import ValDataset, collate_fn
from utils.utils import AverageMeter, Summary, dict_to_cuda, intersectionAndUnionGPU


def parse_args(args):
    parser = argparse.ArgumentParser(description="TESS-SAM eval")
    parser.add_argument("--version", required=True)
    parser.add_argument("--precision", default="bf16", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--image_size", default=224, type=int)
    parser.add_argument(
        "--val_dataset",
        default="refcoco|unc|val",
        type=str,
        choices=[
            "refcoco|unc|val",
            "refcoco|unc|testA",
            "refcoco|unc|testB",
            "refcoco+|unc|val",
            "refcoco+|unc|testA",
            "refcoco+|unc|testB",
            "refcocog|umd|val",
            "refcocog|umd|test",
        ],
    )
    parser.add_argument("--dataset_dir", required=True, type=str)
    parser.add_argument("--local_rank", default=0, type=int)
    return parser.parse_args(args)


def dtype_of(precision: str):
    return {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]


def main(args):
    args = parse_args(args)
    dist.init_process_group("nccl", init_method="env://")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)

    tokenizer, model = TessSamModel.from_checkpoint(
        args.version,
        torch_dtype=dtype_of(args.precision),
        device=f"cuda:{rank}",
    )
    model = DistributedDataParallel(model, device_ids=[rank])
    model.eval()

    val_dataset = ValDataset(
        args.dataset_dir,
        args.val_dataset,
        args.image_size,
        model_type="ori",
        transform=ResizeLongestSide(1024),
    )
    sampler = DistributedSampler(val_dataset, shuffle=False, drop_last=False, rank=rank)
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        pin_memory=False,
        sampler=sampler,
        collate_fn=partial(collate_fn, tokenizer=tokenizer, local_rank=rank),
    )

    giou, ciou = validate(val_loader, model, args)
    if rank == 0:
        print(args.val_dataset)
        print(f"gIoU={giou*100:.1f} cIoU={ciou*100:.1f}")
    dist.destroy_process_group()


def validate(val_loader, model, args):
    intersection_meter = AverageMeter("Intersec", ":6.3f", Summary.SUM)
    union_meter = AverageMeter("Union", ":6.3f", Summary.SUM)
    acc_iou_meter = AverageMeter("gIoU", ":6.3f", Summary.SUM)
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(args.precision)

    for input_dict in tqdm.tqdm(val_loader):
        torch.cuda.empty_cache()
        input_dict = dict_to_cuda(input_dict)
        input_dict["images"] = input_dict["images"].float()
        input_dict["images_evf"] = input_dict["images_evf"].float()

        with torch.no_grad():
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    output_dict = model(**input_dict)
            else:
                output_dict = model(**input_dict)

        pred_masks = output_dict["pred_masks"]
        masks_list = output_dict["gt_masks"][0].int()
        output_list = (pred_masks[0] > 0).int()
        intersection, union, acc_iou = 0.0, 0.0, 0.0
        for mask_i, output_i in zip(masks_list, output_list):
            intersection_i, union_i, _ = intersectionAndUnionGPU(
                output_i.contiguous().clone(), mask_i.contiguous(), 2, ignore_index=255
            )
            intersection += intersection_i
            union += union_i
            acc_iou += intersection_i / (union_i + 1e-10)
            acc_iou[union_i == 0] += 1.0
        intersection, union = intersection.cpu().numpy(), union.cpu().numpy()
        acc_iou = acc_iou.cpu().numpy() / masks_list.shape[0]
        intersection_meter.update(intersection)
        union_meter.update(union)
        acc_iou_meter.update(acc_iou, n=masks_list.shape[0])

    intersection_meter.all_reduce()
    union_meter.all_reduce()
    acc_iou_meter.all_reduce()
    iou_class = intersection_meter.sum / (union_meter.sum + 1e-10)
    return float(acc_iou_meter.avg[1]), float(iou_class[1])


if __name__ == "__main__":
    main(sys.argv[1:])

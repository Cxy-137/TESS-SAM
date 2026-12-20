#!/usr/bin/env python3
"""Evaluate TESS-SAM on RefCOCO / RefCOCO+ / RefCOCOg (cIoU / gIoU)."""

from __future__ import annotations

import argparse
import os
import sys
from functools import partial

import torch
import tqdm
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.segment_anything.utils.transforms import ResizeLongestSide
from model.tess_sam import TessSamModel
from utils.dataset import ValDataset, collate_fn
from utils.utils import AverageMeter, Summary, dict_to_cuda, intersectionAndUnionGPU

ALL_SPLITS = [
    "refcoco|unc|val",
    "refcoco|unc|testA",
    "refcoco|unc|testB",
    "refcoco+|unc|val",
    "refcoco+|unc|testA",
    "refcoco+|unc|testB",
    "refcocog|umd|val",
    "refcocog|umd|test",
]


def parse_args():
    p = argparse.ArgumentParser(description="TESS-SAM evaluation")
    p.add_argument("--version", required=True, help="Checkpoint directory")
    p.add_argument("--dataset_dir", required=True, help="Dataset root (contains refer_seg/)")
    p.add_argument("--precision", default="bf16", choices=["fp32", "bf16", "fp16"])
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument(
        "--val_dataset",
        default="refcoco|unc|val",
        help="One split, or 'all', or splits joined by ||",
    )
    p.add_argument("--max_images", type=int, default=0, help="0=all; >0 for smoke test")
    return p.parse_args()


def dtype_of(precision: str):
    return {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]


@torch.inference_mode()
def eval_split(model, tokenizer, args, split: str):
    ds = ValDataset(
        args.dataset_dir,
        split,
        args.image_size,
        model_type="ori",
        transform=ResizeLongestSide(1024),
    )
    if args.max_images > 0:
        ds = torch.utils.data.Subset(ds, list(range(min(args.max_images, len(ds)))))

    loader = DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=partial(collate_fn, tokenizer=tokenizer, local_rank=0),
    )

    intersection_meter = AverageMeter("Intersec", ":6.3f", Summary.SUM)
    union_meter = AverageMeter("Union", ":6.3f", Summary.SUM)
    acc_iou_meter = AverageMeter("gIoU", ":6.3f", Summary.SUM)
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(args.precision)

    for input_dict in tqdm.tqdm(loader, desc=split):
        input_dict = dict_to_cuda(input_dict)
        input_dict["images"] = input_dict["images"].float()
        input_dict["images_evf"] = input_dict["images_evf"].float()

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

    iou_class = intersection_meter.sum / (union_meter.sum + 1e-10)
    return float(acc_iou_meter.avg[1]), float(iou_class[1])


def main():
    args = parse_args()
    splits = ALL_SPLITS if args.val_dataset == "all" else args.val_dataset.split("||")

    tokenizer, model = TessSamModel.from_checkpoint(
        args.version,
        torch_dtype=dtype_of(args.precision),
        device="cuda",
    )

    print("Loaded TESS-SAM")
    print("  checkpoint:", args.version)

    results = []
    for split in splits:
        giou, ciou = eval_split(model, tokenizer, args, split)
        print(
            f"{split}: gIoU={giou*100:.1f} cIoU={ciou*100:.1f} "
            f"(raw {giou:.4f}/{ciou:.4f})"
        )
        results.append((split, giou, ciou))

    if len(results) > 1:
        print("---")
        print("split\tgIoU\tcIoU")
        for split, giou, ciou in results:
            print(f"{split}\t{giou*100:.1f}\t{ciou*100:.1f}")


if __name__ == "__main__":
    main()

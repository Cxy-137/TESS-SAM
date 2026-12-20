import argparse
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode

from model.segment_anything.utils.transforms import ResizeLongestSide
from model.tess_sam import TessSamModel


def parse_args(args):
    parser = argparse.ArgumentParser(description="TESS-SAM infer")
    parser.add_argument("--version", required=True)
    parser.add_argument("--vis_save_path", default="./infer", type=str)
    parser.add_argument(
        "--precision",
        default="bf16",
        type=str,
        choices=["fp32", "bf16", "fp16"],
    )
    parser.add_argument("--image_size", default=224, type=int)
    parser.add_argument("--image_path", type=str, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    return parser.parse_args(args)


def sam_preprocess(
    x: np.ndarray,
    pixel_mean=torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1),
    pixel_std=torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1),
    img_size=1024,
):
    x = ResizeLongestSide(img_size).apply_image(x)
    h, w = x.shape[:2]
    x = torch.from_numpy(x).permute(2, 0, 1).contiguous()
    x = (x - pixel_mean) / pixel_std
    x = F.pad(x, (0, img_size - w, 0, img_size - h))
    return x, (h, w)


def beit3_preprocess(x: np.ndarray, img_size=224) -> torch.Tensor:
    beit_preprocess = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Resize(
                (img_size, img_size),
                interpolation=InterpolationMode.BICUBIC,
                antialias=None,
            ),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )
    return beit_preprocess(x)


def main(args):
    args = parse_args(args)
    os.makedirs(args.vis_save_path, exist_ok=True)

    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[
        args.precision
    ]
    tokenizer, model = TessSamModel.from_checkpoint(
        args.version, torch_dtype=dtype, device="cuda"
    )

    image_np = cv2.imread(args.image_path)
    image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
    original_size_list = [image_np.shape[:2]]

    image_beit = beit3_preprocess(image_np, args.image_size).cuda().unsqueeze(0)
    image, resize_shape = sam_preprocess(image_np)
    image = image.cuda().unsqueeze(0)
    input_ids = tokenizer(args.prompt, return_tensors="pt")["input_ids"].cuda()

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(args.precision)
    with torch.no_grad():
        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                pred_mask = model.inference(
                    image_beit,
                    image,
                    input_ids,
                    resize_list=[resize_shape],
                    original_size_list=original_size_list,
                )
        else:
            pred_mask = model.inference(
                image_beit,
                image,
                input_ids,
                resize_list=[resize_shape],
                original_size_list=original_size_list,
            )

    pred_mask = (pred_mask.detach().cpu().numpy()[0] > 0).astype(np.uint8) * 255
    save_path = "{}/{}_mask_{}.jpg".format(
        args.vis_save_path,
        os.path.splitext(os.path.basename(args.image_path))[0],
        args.prompt.replace(" ", "_"),
    )
    cv2.imwrite(save_path, pred_mask)
    print("Saved:", save_path)


if __name__ == "__main__":
    main(sys.argv[1:])

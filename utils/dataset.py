"""RefCOCO / RefCOCO+ / RefCOCOg training, validation and collation."""

import os
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pycocotools import mask as maskUtils
from torchvision import transforms

from model.segment_anything.utils.transforms import ResizeLongestSide

from .refer import REFER
from .image_disjoint import build_audit, filter_dataset, save_audit

SUPPORTED_DATASETS = ("refcoco", "refcoco+", "refcocog")


def collate_fn(batch, tokenizer=None, local_rank=-1):
    image_path_list = []
    images_list = []
    images_evf_list = []
    masks_list = []
    label_list = []
    resize_list = []
    sampled_classes_list = []
    annotation_ids = []
    offset_list = [0]
    cnt = 0
    inferences = []
    for (
        image_path,
        images,
        images_evf,
        masks,
        label,
        resize,
        ann_ids,
        sampled_classes,
        inference,
    ) in batch:
        image_path_list.append(image_path)
        images_list.append(images)
        images_evf_list.append(images_evf)
        label_list.append(label)
        masks_list.append(masks.float())
        resize_list.append(resize)
        if len(ann_ids) != len(sampled_classes) or len(ann_ids) != masks.shape[0]:
            raise ValueError("Annotation IDs, expressions and masks must be aligned")
        annotation_ids.extend(ann_ids)
        sampled_classes_list.extend(sampled_classes)
        cnt += len(sampled_classes)
        offset_list.append(cnt)
        inferences.append(inference)

    input_ids = [
        tokenizer(prompt, return_tensors="pt").input_ids[0]
        for prompt in sampled_classes_list
    ]
    input_ids = torch.nn.utils.rnn.pad_sequence(
        input_ids, batch_first=True, padding_value=tokenizer.pad_token_id
    )
    if not inferences[0]:
        input_ids = input_ids[:, :tokenizer.model_max_length]
    attention_masks = input_ids.ne(tokenizer.pad_token_id)

    return {
        "image_paths": image_path_list,
        "images": torch.stack(images_list, dim=0),
        "images_evf": torch.stack(images_evf_list, dim=0),
        "input_ids": input_ids,
        "attention_masks": attention_masks,
        "masks_list": masks_list,
        "label_list": label_list,
        "resize_list": resize_list,
        "offset": torch.LongTensor(offset_list),
        "annotation_ids": torch.tensor(annotation_ids, dtype=torch.long),
        "sampled_classes_list": sampled_classes_list,
        "inference": inferences[0],
    }


class ValDataset(torch.utils.data.Dataset):
    pixel_mean = torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
    pixel_std = torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)
    img_size = 1024
    ignore_label = 255

    def __init__(
        self,
        base_image_dir,
        val_dataset,
        image_size=224,
        model_type="ori",
        transform=None,
    ):
        if transform is None:
            transform = ResizeLongestSide(1024)
        assert isinstance(transform, ResizeLongestSide)
        self.model_type = model_type
        self.base_image_dir = base_image_dir

        splits = val_dataset.split("|")
        if len(splits) != 3:
            raise ValueError(
                f"Expected ds|splitBy|split, got {val_dataset!r}. "
                f"Supported datasets: {SUPPORTED_DATASETS}"
            )
        ds, split_by, split = splits
        if ds not in SUPPORTED_DATASETS:
            raise ValueError(
                f"Unsupported dataset {ds!r}. Supported: {SUPPORTED_DATASETS}"
            )

        refer_root = os.path.join(base_image_dir, "refer_seg")
        refer_api = REFER(refer_root, ds, split_by)
        ref_ids_val = refer_api.getRefIds(split=split)
        images_ids_val = refer_api.getImgIds(ref_ids=ref_ids_val)
        refs_val = refer_api.loadRefs(ref_ids=ref_ids_val)

        refer_seg_ds = {"images": [], "annotations": refer_api.Anns, "img2refs": {}}
        for item in refer_api.loadImgs(image_ids=images_ids_val):
            item = item.copy()
            item["file_name"] = os.path.join(
                refer_root,
                "images/mscoco/images/train2014",
                item["file_name"],
            )
            refer_seg_ds["images"].append(item)
        for ref in refs_val:
            image_id = ref["image_id"]
            refer_seg_ds["img2refs"][image_id] = refer_seg_ds["img2refs"].get(
                image_id, []
            ) + [ref]
        self.refer_seg_ds = refer_seg_ds

        self.transform = transform
        self.image_preprocessor = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Resize(
                    (image_size, image_size), interpolation=3, antialias=None
                ),
                transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
            ]
        )

    def __len__(self):
        return len(self.refer_seg_ds["images"])

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.pixel_mean) / self.pixel_std
        h, w = x.shape[-2:]
        x = F.pad(x, (0, self.img_size - w, 0, self.img_size - h))
        return x

    def __getitem__(self, idx):
        return self.get_sample(idx)

    def get_sample(self, idx, num_classes=None):
        # None: evaluation; 0: training with all expressions; positive: explicit cap.
        if num_classes is not None and num_classes < 0:
            raise ValueError("num_classes must be nonnegative or None")
        refer_seg_ds = self.refer_seg_ds
        image_info = refer_seg_ds["images"][idx]
        image_path = image_info["file_name"]
        image_id = image_info["id"]
        refs = refer_seg_ds["img2refs"][image_id]
        if len(refs) == 0:
            raise ValueError(f"image {image_id} has no refs")

        sents, ann_ids = [], []
        for ref in refs:
            for sent in ref["sentences"]:
                text = sent["sent"]
                sents.append(text if num_classes is not None else text.strip().lower())
                ann_ids.append(ref["ann_id"])

        if num_classes is not None and num_classes > 0 and len(sents) > num_classes:
            indices = np.random.choice(len(sents), num_classes, replace=False)
            sents = [sents[i] for i in indices]
            ann_ids = [ann_ids[i] for i in indices]
        if not sents:
            raise ValueError(f"image {image_id} has no referring expressions")

        masks = []
        annotations = refer_seg_ds["annotations"]
        for i, ann_id in enumerate(ann_ids):
            ann = annotations[ann_id]
            segmentation = ann["segmentation"]
            if not segmentation:
                m = np.zeros((image_info["height"], image_info["width"]))
            else:
                if isinstance(segmentation, list) and isinstance(segmentation[0], list):
                    rle = maskUtils.frPyObjects(
                        segmentation,
                        image_info["height"],
                        image_info["width"],
                    )
                else:
                    rle = segmentation if isinstance(segmentation, list) else [segmentation]
                    rle = [
                        maskUtils.frPyObjects(part, image_info["height"], image_info["width"])
                        if isinstance(part["counts"], list) else part
                        for part in rle
                    ]
                m = maskUtils.decode(rle)
                if m.ndim == 3:
                    m = np.any(m, axis=2)
            masks.append((m > 0).astype(np.uint8))

        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_evf = self.image_preprocessor(image)
        image = self.transform.apply_image(image)
        resize = image.shape[:2]
        image = self.preprocess(torch.from_numpy(image).permute(2, 0, 1).contiguous())
        masks = torch.from_numpy(np.stack(masks, axis=0))
        labels = torch.ones(masks.shape[1], masks.shape[2]) * self.ignore_label
        return image_path, image, image_evf, masks, labels, resize, ann_ids, sents, num_classes is None


class TrainDataset(torch.utils.data.Dataset):
    """Sample a subset and image, retaining all expressions by default.

    Subsets and images are sampled uniformly, independently of the supplied index.
    Multiple expressions from each image are retained for the HNRCL objective.
    """

    def __init__(self, base_image_dir, samples_per_epoch, image_size=224,
                 num_classes_per_sample=0, refer_seg_data="refcoco||refcoco+||refcocog",
                 *, audit_path=None):
        if samples_per_epoch < 1 or num_classes_per_sample < 0:
            raise ValueError("samples_per_epoch must be positive; num_classes_per_sample must be nonnegative")
        names = refer_seg_data.split("||")
        if not names or len(set(names)) != len(names):
            raise ValueError("refer_seg_data must contain distinct dataset names")
        excluded, self.exclusion_report = build_audit(base_image_dir)
        self.exclusion_report["training_subsets"] = names
        self.datasets = []
        for name in names:
            split_by = "umd" if name == "refcocog" else "unc"
            dataset = ValDataset(base_image_dir, f"{name}|{split_by}|train", image_size)
            filter_dataset(dataset, excluded)
            expected = self.exclusion_report["benchmarks"][name]["train_images_after"]
            if len(dataset) != expected:
                raise ValueError(f"{name}: expected {expected} training images, loaded {len(dataset)}")
            self.datasets.append(dataset)
        if audit_path is not None:
            save_audit(self.exclusion_report, audit_path)
            for name, dataset in zip(names, self.datasets):
                print(f"[Train] {name}: {len(dataset)} images after exclusion")
        self.samples_per_epoch = samples_per_epoch
        self.num_classes_per_sample = num_classes_per_sample

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, idx):
        dataset = random.choice(self.datasets)
        return dataset.get_sample(random.randrange(len(dataset)), self.num_classes_per_sample)

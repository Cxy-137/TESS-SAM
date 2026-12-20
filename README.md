# TESS-SAM

**TESS-SAM: Text-Aware Enhancement–Suppression Calibration and Multi-Scale Slot Competition for Referring Image Segmentation**

**Xiyue Cao** · Unpublished manuscript

TESS-SAM segments the object described by a natural language expression.

Use Python 3.10, a CUDA-capable GPU and [Git LFS](https://git-lfs.com/). The tested environment uses PyTorch 2.10 and torchvision 0.25.

## Weights and inference

Download one checkpoint and predict a mask for your image.

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Cxy-137/TESS-SAM.git
cd TESS-SAM
python -m pip install -r requirements.txt
git lfs pull --include="weights/shared-*,weights/seed-42-*"
python scripts/prepare_weights.py seed-42
python inference.py --version checkpoints/seed-42 --image_path image.jpg --prompt "the person on the left" --precision bf16
```

The mask is saved in `infer/`. For another checkpoint, substitute `seed-0` or `seed-3407` for `seed-42` in the last three commands.

## Data

Download [RefCOCO, RefCOCO+ and RefCOCOg annotations](https://github.com/hustvl/EVF-SAM#data-preparation) and the [COCO 2014 training images](https://cocodataset.org/#download). Use the following layout.

```text
datasets/refer_seg/
├── images/mscoco/images/train2014/COCO_train2014_*.jpg
├── refcoco/     instances.json  refs(unc).p
├── refcoco+/    instances.json  refs(unc).p
└── refcocog/    instances.json  refs(umd).p
```

## Joint training

Prepare all three annotation sets for joint training. The current loader excludes images from every validation and test split across the three benchmarks. This check applies only to data loaded by the current training script.

```bash
python train.py --version checkpoints/seed-42 --dataset_dir datasets \
  --output_dir runs/tess --precision bf16 --batch_size 1 \
  --refer_seg_data 'refcoco||refcoco+||refcocog' \
  --hnrcl-loss-weight 0.5 --msc-loss --msc-loss-weight 0.5
```

To initialize from the [released EVF-SAM model](https://huggingface.co/YxZhang/evf-sam), set `--version YxZhang/evf-sam` and add `--ignore_mismatched_sizes --msc-mask-prompt --msc-multi-scale --msc-ms-fuse concat_conv`. For epoch-boundary recovery from your own training run, use `--resume runs/tess/epoch-N/train_state.pt` with the same model and optimizer settings.

## Evaluation

```bash
python scripts/eval_refcoco.py --version checkpoints/seed-42 \
  --dataset_dir datasets --val_dataset all --precision bf16
```

Use `--val_dataset 'refcoco|unc|val'` for one split. The evaluator reports cumulative IoU and mean per-expression IoU (gIoU).

## Attribution

If you use this implementation or its weights, please cite the repository and credit the author. A publication citation will be added when available.

```bibtex
@misc{cao_tess_sam,
  author = {Cao, Xiyue},
  title = {{TESS-SAM}: Text-Aware Enhancement--Suppression Calibration and Multi-Scale Slot Competition for Referring Image Segmentation},
  howpublished = {\url{https://github.com/Cxy-137/TESS-SAM}},
  note = {Software accompanying an unpublished manuscript}
}
```

We acknowledge [EVF-SAM](https://github.com/hustvl/EVF-SAM), [Segment Anything](https://github.com/facebookresearch/segment-anything), [BEiT-3](https://github.com/microsoft/unilm/tree/master/beit3) and [REFER](https://github.com/lichengunc/refer). See [LICENSE](LICENSE) and the respective upstream terms for third-party components and datasets.

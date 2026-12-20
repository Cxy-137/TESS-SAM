"""Image-level exclusion for the UNC/UNC/UMD RefCOCO benchmark protocol."""
import json
import pickle
from pathlib import Path

BENCHMARKS = {'refcoco': 'unc', 'refcoco+': 'unc', 'refcocog': 'umd'}


def build_audit(dataset_dir):
    """Always inspect all three benchmarks, even when training on a subset."""
    train_ids, excluded, details = {}, set(), {}
    for name, split_by in BENCHMARKS.items():
        path = Path(dataset_dir) / 'refer_seg' / name / f'refs({split_by}).p'
        with path.open('rb') as stream:
            refs = pickle.load(stream)
        splits = {}
        for ref in refs:
            split = ref['split']
            if split not in ('train', 'val', 'test', 'testA', 'testB', 'testC'):
                raise ValueError(f'Unrecognized split {split!r} in {path}')
            splits.setdefault(split, set()).add(int(ref['image_id']))
        required = {'train', 'val', 'test'} if split_by == 'umd' else {'train', 'val', 'testA', 'testB'}
        missing = required.difference(splits)
        if missing:
            raise ValueError(f'Missing splits {sorted(missing)} in {path}')
        train_ids[name] = splits['train']
        for split, ids in splits.items():
            if split != 'train':
                excluded.update(ids)
        details[name] = {'split_by': split_by,
                         'images_per_split': {k: len(v) for k, v in splits.items()}}
    for name, ids in train_ids.items():
        details[name].update(train_images_before=len(ids),
                             train_images_removed=len(ids & excluded),
                             train_images_after=len(ids - excluded))
    return excluded, {'protocol': 'exclude_union_of_val_test_image_ids',
                       'benchmarks': details,
                       'excluded_image_ids': sorted(excluded),
                       'excluded_images': len(excluded),
                       'note': 'COCO image IDs shared across UNC/UNC/UMD; does not certify checkpoint pretraining data.'}


def filter_dataset(dataset, excluded):
    data = dataset.refer_seg_ds
    images = [im for im in data['images'] if int(im['id']) not in excluded]
    if not images:
        raise ValueError('Image-disjoint filtering removed every training image')
    retained = {int(im['id']) for im in images}
    data['images'] = images
    data['img2refs'] = {key: refs for key, refs in data['img2refs'].items()
                        if int(key) in retained}
    if retained & excluded:
        raise AssertionError('Held-out image leaked into training')


def save_audit(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + '\n')

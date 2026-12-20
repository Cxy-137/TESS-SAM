import json
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from utils.dataset import TrainDataset
from utils.image_disjoint import BENCHMARKS, build_audit, filter_dataset


class ImageDisjointTests(unittest.TestCase):
    def test_cross_dataset_union_and_all_expressions_removed(self):
        with tempfile.TemporaryDirectory() as root:
            for i, (name, split_by) in enumerate(BENCHMARKS.items()):
                folder = Path(root) / 'refer_seg' / name
                folder.mkdir(parents=True)
                refs = [{'split': 'train', 'image_id': 100},
                        {'split': 'train', 'image_id': 10},
                        {'split': 'val', 'image_id': 10 + i},
                        {'split': 'test' if split_by == 'umd' else 'testA', 'image_id': 20 + i}]
                if split_by == 'unc':
                    refs.append({'split': 'testB', 'image_id': 30 + i})
                (folder / f'refs({split_by}).p').write_bytes(pickle.dumps(refs))
            excluded, report = build_audit(root)
            self.assertEqual(excluded, {10, 11, 12, 20, 21, 22, 30, 31})
            self.assertEqual(report['benchmarks']['refcocog']['train_images_removed'], 1)
            # Image 10 is held out by RefCOCO but present in RefCOCOg train.
            class Subset:
                def __len__(self):
                    return len(self.refer_seg_ds['images'])

            subset = Subset()
            subset.refer_seg_ds = {
                'images': [{'id': 10}, {'id': 100}],
                'img2refs': {10: ['expression1', 'expression2'], 100: ['keep']}}
            path = Path(root) / 'run' / 'audit.json'
            with patch('utils.dataset.ValDataset', return_value=subset):
                dataset = TrainDataset(root, 1, refer_seg_data='refcocog', audit_path=path)
            self.assertEqual(json.loads(path.read_text()), dataset.exclusion_report)
            self.assertEqual(dataset.exclusion_report['training_subsets'], ['refcocog'])
            self.assertEqual(subset.refer_seg_ds['images'], [{'id': 100}])
            self.assertEqual(subset.refer_seg_ds['img2refs'], {100: ['keep']})

            path = Path(root) / 'refer_seg/refcoco/refs(unc).p'
            refs = pickle.loads(path.read_bytes())
            path.write_bytes(pickle.dumps([r for r in refs if r['split'] != 'testB']))
            with self.assertRaisesRegex(ValueError, 'testB'):
                build_audit(root)

    def test_empty_training_and_missing_benchmark_fail(self):
        dataset = SimpleNamespace(refer_seg_ds={'images': [{'id': 10}], 'img2refs': {10: []}})
        with self.assertRaises(ValueError):
            filter_dataset(dataset, {10})
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError):
                build_audit(root)

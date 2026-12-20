"""Small regression tests; no pretrained weights or GPU required."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch
from pycocotools import mask as mask_utils
from torch import nn

import train
from utils.dataset import ValDataset, collate_fn


class TrainingTests(unittest.TestCase):
    def test_partial_accumulation_matches_full_batch_updates(self):
        model = nn.Linear(1, 1, bias=False)
        reference = nn.Linear(1, 1, bias=False)
        reference.load_state_dict(model.state_dict())
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        ref_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
        scheduler = train.build_scheduler(optimizer, 2, 0)
        ref_scheduler = train.build_scheduler(ref_optimizer, 2, 0)
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        x = torch.tensor([[1.0], [2.0], [3.0]])
        updates = 0
        for step in range(3):
            size, update = train.accumulation_window(step, 3, 2)
            (model(x[step:step + 1]).square().mean() / size).backward()
            if update:
                updates += train.optimizer_update(optimizer, scheduler, scaler, list(model.parameters()), 1e6)
        for group in (x[:2], x[2:]):
            reference(group).square().mean().backward()
            ref_optimizer.step()
            ref_optimizer.zero_grad()
            ref_scheduler.step()
        self.assertEqual(updates, 2)
        torch.testing.assert_close(model.weight, reference.weight)
        self.assertEqual(train.accumulation_window(0, 1, 4), (1, True))

    def test_overflow_does_not_advance_scheduler(self):
        class OverflowScaler:
            scale = 8.0
            def unscale_(self, optimizer):
                pass
            def get_scale(self):
                return self.scale
            def step(self, optimizer):
                pass
            def update(self):
                self.scale /= 2
        parameter = nn.Parameter(torch.ones(1))
        optimizer = torch.optim.SGD([parameter], lr=0.1)
        scheduler = train.build_scheduler(optimizer, 3, 0)
        old_epoch = scheduler.last_epoch
        self.assertFalse(train.optimizer_update(optimizer, scheduler, OverflowScaler(), [parameter], 1))
        self.assertEqual(scheduler.last_epoch, old_epoch)

    def test_collation_preserves_image_expression_offsets_and_truncates(self):
        class Tokenizer:
            pad_token_id = 1
            model_max_length = 3
            def __call__(self, text, **kwargs):
                return SimpleNamespace(input_ids=torch.tensor([[0, 5, 6, 7, 2]]))
        def sample(count):
            return ('image', torch.zeros(3, 8, 8), torch.zeros(3, 4, 4),
                    torch.ones(count, 4, 5), torch.ones(4, 5), (4, 5), [42] * count, ['text'] * count, False)
        batch = collate_fn([sample(2), sample(1)], Tokenizer())
        self.assertEqual(batch['offset'].tolist(), [0, 2, 3])
        self.assertEqual(batch['annotation_ids'].tolist(), [42, 42, 42])
        self.assertEqual(batch['input_ids'].shape, (3, 3))
        self.assertFalse(batch['inference'])
        self.assertEqual(batch['masks_list'][0].dtype, torch.float32)

    def test_validation_counts_all_images_and_empty_masks(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(1))
            def forward(self, **kwargs):
                return {
                    'pred_masks': [torch.ones(1, 2, 2), -torch.ones(2, 2, 2)],
                    'gt_masks': [torch.ones(1, 2, 2), torch.stack([torch.ones(2, 2), torch.zeros(2, 2)])],
                }
        model = Model()
        with patch.object(train, 'dict_to_cuda', side_effect=lambda x: x):
            giou, ciou = train.validate_epoch([{}], model, SimpleNamespace(precision='fp32'))
        self.assertAlmostEqual(giou, 2 / 3)
        self.assertAlmostEqual(ciou, 0.5)
        self.assertTrue(model.training)

    def test_model_options_preserve_config_and_explicit_false(self):
        args = train.parse_args(['--version', 'unused', '--dataset_dir', 'unused', '--no-msc-mask-prompt'])
        config = train.TessConfig(use_msc_mask_prompt=True, msc_multi_scale=True, hnrcl_loss_weight=0.2)
        options = train.model_options(config, args)
        self.assertFalse(options['use_msc_mask_prompt'])
        self.assertTrue(options['msc_multi_scale'])
        self.assertEqual(options['hnrcl_loss_weight'], 0.2)
        self.assertEqual(train.renamed_key('ganet_single_branch.sa2d.proj.weight'), 'msc.sa2d.proj.weight')
        self.assertEqual(train.renamed_key('prompt_text_from_tccl.0.weight'), 'prompt_text_from_hnrcl.0.weight')
        self.assertEqual(train.renamed_key('cosine_gate.image_proj.weight'), 'sces_gate.image_proj.weight')

    def test_older_checkpoint_recovers_unsaved_training_switches(self):
        with tempfile.TemporaryDirectory() as root:
            Path(root, 'args.json').write_text('{"argv": ["train.py", "--unfreeze-beit-last-n", "2", '
                                               '"--unfreeze-sam-last-n", "4", "--sam_batch_image_encoder"]}')
            options = train.model_options(train.TessConfig(),
                train.parse_args(['--version', root, '--dataset_dir', root]),
                train.recorded_model_options(root))
            self.assertEqual(options['unfreeze_beit_last_n'], 2)
            self.assertEqual(options['unfreeze_sam_last_n'], 4)
            self.assertTrue(options['sam_batch_image_encoder'])

    def test_inference_loader_honors_saved_disabled_branches(self):
        class TinyTess(train.TessSamModel):
            def __init__(self, config, **kwargs):
                nn.Module.__init__(self)
                self.anchor = nn.Parameter(torch.zeros(1))
                self.sces_gate = SimpleNamespace(use_spatial_gate=True, use_channel_gate=True)
                self.prompt_use_hnrcl_text = True
                self.use_msc_mask_prompt = True
        with tempfile.TemporaryDirectory() as root:
            config = train.TessConfig(sces_use_spatial=False, sces_use_channel=False,
                                      use_msc_mask_prompt=False, prompt_use_hnrcl_text=False)
            config.save_pretrained(root)
            torch.save({'anchor': torch.ones(1)}, Path(root) / 'pytorch_model.bin')
            with patch('transformers.AutoTokenizer.from_pretrained', return_value=object()):
                _, model = TinyTess.from_checkpoint(root, device='cpu')
            self.assertEqual(model.anchor.item(), 1)
            self.assertFalse(model.sces_gate.use_spatial_gate)
            self.assertFalse(model.sces_gate.use_channel_gate)
            self.assertFalse(model.prompt_use_hnrcl_text)
            self.assertFalse(model.use_msc_mask_prompt)

    def test_training_masks_are_binary_and_aligned_with_sampled_text(self):
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root) / 'image.png')
            cv2.imwrite(path, np.zeros((8, 8, 3), np.uint8))
            rle = mask_utils.encode(np.asfortranarray(np.eye(8, dtype=np.uint8)))
            rle['counts'] = rle['counts'].decode()
            polygons = [[0, 0, 5, 0, 5, 5, 0, 5], [1, 1, 6, 1, 6, 6, 1, 6]]
            dataset = ValDataset.__new__(ValDataset)
            dataset.img_size = 8
            dataset.image_preprocessor = lambda image: torch.from_numpy(image).permute(2, 0, 1).float()
            dataset.transform = SimpleNamespace(apply_image=lambda image: image)
            dataset.refer_seg_ds = {
                'images': [{'id': 1, 'file_name': path, 'height': 8, 'width': 8}],
                'annotations': {i: {'segmentation': seg} for i, seg in enumerate([polygons, rle, []])},
                'img2refs': {1: [{'ann_id': i, 'sentences': [{'sent': str(i)}]} for i in range(3)]},
            }
            with patch('numpy.random.choice', return_value=np.array([2, 0])):
                sample = dataset.get_sample(0, 2)
            self.assertFalse(sample[-1])
            self.assertEqual(sample[-2], ['2', '0'])
            self.assertEqual(sample[6], [2, 0])
            masks = sample[3]
            self.assertEqual(masks.shape, (2, 8, 8))
            self.assertEqual(masks[0].sum(), 0)
            self.assertTrue(((masks == 0) | (masks == 1)).all())
            # More than three expressions, including several for the same object.
            dataset.refer_seg_ds['img2refs'][1][0]['sentences'] = [
                {'sent': ' First '}, {'sent': 'Second'}, {'sent': 'Third'}]
            with patch('numpy.random.choice', side_effect=AssertionError('must not subsample')):
                full = dataset.get_sample(0, 0)
                val = dataset.get_sample(0)
            self.assertFalse(full[-1])
            self.assertTrue(val[-1])
            self.assertEqual(full[6], [0, 0, 0, 1, 2])
            self.assertEqual(full[-2], [' First ', 'Second', 'Third', '1', '2'])
            self.assertEqual(val[-2][0], 'first')
            self.assertEqual(full[3].shape, (5, 8, 8))
            self.assertEqual(full[3][3].sum(), 8)
            args = train.parse_args(['--version', 'unused', '--dataset_dir', 'unused'])
            self.assertEqual(args.num_classes_per_sample, 0)



if __name__ == '__main__':
    unittest.main()

"""Instance filtering regression tests with independently enumerated negatives."""
import unittest
import torch
from torch import nn
from torch.nn import functional as F
from model.tess_sam import TessSamModel


class HNRCLTests(unittest.TestCase):
    def model(self, dynamic=True, detach=True):
        model = TessSamModel.__new__(TessSamModel)
        nn.Module.__init__(model)
        model.hnrcl_proj_v = nn.Identity()
        model.hnrcl_proj_t = nn.Identity()
        model.hnrcl_logit_scale = nn.Parameter(torch.tensor(0.7))
        model.hnrcl_dynamic_reweight = dynamic
        model.hnrcl_weight_detach = detach
        model.hnrcl_tau_start = 2.0
        model.hnrcl_tau_end = 10.0
        model.hnrcl_tau_warmup_epochs = 1.0
        model.hnrcl_hard_warmup_epochs = 1.0
        model.hnrcl_weight_smooth = 0.05
        return model

    def test_loss_matches_explicit_instance_filter_and_gradients(self):
        for dynamic in (False, True):
            for detach in (False, True):
                for progress in (0.0, 0.4, 2.0):
                    for ids in ([1, 1, 2, 3], [1, 2, 3, 4]):
                        with self.subTest(dynamic=dynamic, detach=detach, progress=progress, ids=ids):
                            torch.manual_seed(7)
                            model = self.model(dynamic, detach)
                            v = torch.randn(4, 5, requires_grad=True)
                            t = torch.randn(4, 5, requires_grad=True)
                            loss = model._compute_hnrcl_loss(v[:, :, None, None], t, torch.tensor([0, 4]),
                                progress, torch.tensor(ids))
                            fv, ft = F.normalize(v, dim=-1), F.normalize(t, dim=-1)
                            logits = model.hnrcl_logit_scale.exp() * (fv @ ft.T)
                            expected = []
                            for r in range(4):
                                neg = [k for k in range(4) if ids[k] != ids[r]]
                                pos = logits[r, r]
                                if dynamic:
                                    sim = ft[r] @ ft[neg].T
                                    if detach:
                                        sim = sim.detach()
                                    ratio = min(progress, 1.0)
                                    hard = F.softmax((2 + 8 * ratio) * sim, dim=0)
                                    weights = (1 - ratio) / len(neg) + ratio * hard
                                    weights = .95 * weights + .05 / len(neg)
                                    expected.append(torch.logaddexp(pos, torch.logsumexp(logits[r, neg] + weights.log(), 0)) - pos)
                                else:
                                    expected.append(torch.logsumexp(logits[r, [r] + neg], 0) - pos)
                            reference = torch.stack(expected).mean()
                            torch.testing.assert_close(loss, reference)
                            actual_grad = torch.autograd.grad(loss, (v, t), retain_graph=True)
                            expected_grad = torch.autograd.grad(reference, (v, t))
                            for a, b in zip(actual_grad, expected_grad):
                                self.assertTrue(torch.isfinite(a).all())
                                torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)

    def test_no_negatives_and_image_isolation(self):
        for dynamic in (False, True):
            model = self.model(dynamic)
            v = torch.randn(5, 3, 1, 1, requires_grad=True)
            t = torch.randn(5, 3, requires_grad=True)
            ids = torch.tensor([9, 9, 9, 9, 10])
            loss = model._compute_hnrcl_loss(v, t, torch.tensor([0, 2, 3, 5]), annotation_ids=ids)
            reference = model._compute_hnrcl_loss(v[3:], t[3:], torch.tensor([0, 2]), annotation_ids=ids[3:])
            torch.testing.assert_close(loss, reference)
            zero = model._compute_hnrcl_loss(v[:3], t[:3], torch.tensor([0, 2, 3]), annotation_ids=ids[:3])
            self.assertEqual(zero.item(), 0.0)
            zero.backward()
            self.assertTrue(torch.isfinite(v.grad).all())
            self.assertEqual(v.grad.abs().sum().item(), 0.0)

    def test_missing_or_misaligned_ids_fail(self):
        model = self.model()
        for ids in (None, torch.tensor([1]), torch.tensor([1., 2.])):
            with self.assertRaises(ValueError):
                model._compute_hnrcl_loss(torch.ones(2, 3, 1, 1), torch.ones(2, 3),
                    torch.tensor([0, 2]), annotation_ids=ids)

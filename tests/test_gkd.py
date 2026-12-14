import math
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

if find_spec("torch") is None:
    raise unittest.SkipTest("GKD loss tests require PyTorch")

import torch

from src.gkd import assert_shared_tokenizer, reverse_kl_loss


class GkdTests(unittest.TestCase):
    def test_forward_uses_teacher_weights_with_no_teacher_gradient(self):
        from src.gkd import distillation_kl_loss
        s = torch.tensor([[[0., 2.], [0., 0.]]], requires_grad=True)
        t = torch.tensor([[[1., -1.], [0., 0.]]], requires_grad=True)
        labels = torch.tensor([[-100, 1]])
        loss = distillation_kl_loss(s, t, labels, direction="forward", teacher_temperature=0.5)
        p = (t[0, 0].detach() / 0.5).softmax(-1)
        q = s[0, 0].detach().softmax(-1)
        torch.testing.assert_close(loss, (p * (p.log() - q.log())).sum())
        loss.backward()
        torch.testing.assert_close(s.grad[0, 0], q - p)
        self.assertIsNone(t.grad)

    @unittest.skipUnless(find_spec("transformers"), "generation requires Transformers")
    def test_qwen_defaults_cannot_replace_rollout_or_greedy_evaluation(self):
        from tools.run_gkd import generate
        from unittest.mock import Mock

        model = Mock(device="cpu")
        model.generate.return_value = torch.tensor([[10, 11]])
        tokenizer = SimpleNamespace(eos_token_id=11, pad_token_id=0)
        for sample in (True, False):
            self.assertEqual(generate(model, tokenizer, [10], 4, sample), [11])
            options = model.generate.call_args.kwargs
            self.assertIs(options["use_model_defaults"], False)
            config = options["generation_config"]
            self.assertEqual(config.do_sample, sample)
            if sample:
                self.assertEqual((config.temperature, config.top_p, config.top_k), (1.0, 1.0, 0))

    def test_reverse_direction_causal_shift_padding_and_gradients(self):
        # Only token 2 of row 0 is in the response. The other row has a
        # two-token response on which teacher and student perfectly agree.
        student = torch.zeros(2, 4, 2)
        teacher = torch.zeros_like(student)
        student[0, 1] = torch.tensor([0.8, 0.2]).log()
        teacher[0, 1] = torch.tensor([0.1, 0.9]).log()
        teacher[0, 0] = torch.tensor([7.0, -7.0])  # Prompt target.
        teacher[0, 2] = torch.tensor([-6.0, 6.0])  # Padding target.
        student.requires_grad_()
        teacher.requires_grad_()
        labels = torch.tensor([[-100, -100, 1, -100], [-100, 0, 1, -100]])

        loss = reverse_kl_loss(student, teacher, labels)
        expected = (0.8 * math.log(0.8 / 0.1) + 0.2 * math.log(0.2 / 0.9)) / 2
        self.assertAlmostEqual(loss.item(), expected, places=6)
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertGreater(student.grad[0, 1, 0].item(), 0)
        self.assertLess(student.grad[0, 1, 1].item(), 0)
        self.assertEqual(torch.count_nonzero(student.grad).item(), 2)

    def test_teacher_temperature_and_unobserved_vocabulary_entries(self):
        student = torch.zeros(1, 2, 3, dtype=torch.bfloat16)
        teacher = torch.tensor([[[0.0, 1.0, -1.0], [0.0, 0.0, 0.0]]])
        labels = torch.tensor([[-100, 0]])
        loss = reverse_kl_loss(student, teacher, labels, teacher_temperature=0.5)
        expected = math.log((1 + math.exp(2) + math.exp(-2)) / 3)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertAlmostEqual(loss.item(), expected, places=6)

    def test_incompatible_shapes_and_empty_response(self):
        logits = torch.zeros(1, 2, 3)
        with self.assertRaisesRegex(ValueError, "shape"):
            reverse_kl_loss(logits, logits[:, :, :2], torch.tensor([[-100, 0]]))
        with self.assertRaisesRegex(ValueError, "response token"):
            reverse_kl_loss(logits, logits, torch.tensor([[-100, -100]]))

    def test_token_ids_must_match_even_for_equal_size_vocabularies(self):
        def tokenizer(mapping, eos=1):
            return SimpleNamespace(get_vocab=lambda: mapping, bos_token_id=None,
                                   eos_token_id=eos, pad_token_id=1)

        student = tokenizer({"a": 0, "b": 1})
        assert_shared_tokenizer(student, tokenizer({"b": 1, "a": 0}))
        with self.assertRaisesRegex(ValueError, "mappings"):
            assert_shared_tokenizer(student, tokenizer({"a": 1, "b": 0}))
        with self.assertRaisesRegex(ValueError, "eos_token_id"):
            assert_shared_tokenizer(student, tokenizer({"a": 0, "b": 1}, eos=0))

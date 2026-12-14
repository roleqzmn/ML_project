import argparse
import unittest
from pathlib import Path

import torch

from experiments import select_runs
from models import BaselineCNN, ResidualBlock, create_model
from train import OPTIMIZERS, create_scheduler, optimizer_options, possible_overfitting


class BaselineTests(unittest.TestCase):
    def test_original_checkpoint(self):
        path = Path(__file__).parent / "results_m1" / "model.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = create_model(checkpoint.get("model_name", "baseline")).eval()
        self.assertIsInstance(model, BaselineCNN)
        model.load_state_dict(checkpoint["model"], strict=True)

        length = checkpoint["sample_rate"] * checkpoint["seconds"]
        noise = torch.randn(length, generator=torch.Generator().manual_seed(42))
        audio = torch.stack([torch.zeros(length), noise])
        with torch.inference_mode():
            logits = model(audio)
            single = model(audio[1:])
        self.assertEqual(logits.shape, (2,))
        self.assertEqual(single.shape, (1,))
        self.assertTrue(torch.isfinite(logits).all())
        torch.testing.assert_close(single, logits[1:], rtol=1e-4, atol=1e-4)


class ImprovedTests(unittest.TestCase):
    def test_layer_order(self):
        nn = torch.nn
        for position in ("none", "before", "after"):
            for p in (0.0, 0.3):
                with self.subTest(position=position, dropout=p):
                    model = create_model("improved", batch_norm=position, dropout=p)
                    block = [nn.Conv2d, nn.ReLU, nn.MaxPool2d]
                    if position != "none":
                        block.insert(1 if position == "before" else 2, nn.BatchNorm2d)
                    head = [nn.AdaptiveAvgPool2d, nn.Flatten, nn.Linear, nn.ReLU]
                    if p:
                        head.append(nn.Dropout)
                        self.assertEqual(model.network[-2].p, p)
                    self.assertEqual([type(layer) for layer in model.network], block * 3 + head + [nn.Linear])

    def test_without_regularization_matches_baseline(self):
        baseline = create_model("baseline").eval()
        model = create_model("improved", batch_norm="none", dropout=0).eval()
        model.load_state_dict(baseline.state_dict())
        audio = torch.randn(2, 32000, generator=torch.Generator().manual_seed(42))
        with torch.inference_mode():
            torch.testing.assert_close(model(audio), baseline(audio), rtol=0, atol=0)


class DeepTests(unittest.TestCase):
    def test_variants(self):
        nn = torch.nn
        variants = {
            "standard": ([16, 32, 64, 128], 4, 130529),
            "double": ([16, 16, 32, 32, 64, 64], 3, 88753),
            "wide": ([32, 64, 128], 3, 126017),
        }
        for variant, (channels, pools, parameters) in variants.items():
            with self.subTest(variant=variant):
                model = create_model("deep", variant=variant).eval()
                layers = model.network
                self.assertEqual([m.out_channels for m in layers if isinstance(m, nn.Conv2d)], channels)
                self.assertEqual(sum(isinstance(m, nn.MaxPool2d) for m in layers), pools)
                self.assertEqual(sum(p.numel() for p in model.parameters()), parameters)
                self.assertEqual(layers[-2].p, 0.3)
                with torch.inference_mode():
                    logits = model(torch.zeros(1, 32000))
                self.assertEqual(logits.shape, (1,))
                self.assertTrue(torch.isfinite(logits).all())

    def test_unknown_variant(self):
        with self.assertRaises(ValueError):
            create_model("deep", variant="unknown")


class ResidualTests(unittest.TestCase):
    def test_matches_double_architecture(self):
        model = create_model("residual")
        reference = create_model("deep", variant="double")
        self.assertEqual([p.shape for p in model.parameters()],
                         [p.shape for p in reference.parameters()])
        self.assertEqual(sum(isinstance(m, ResidualBlock) for m in model.network), 3)
        self.assertEqual(sum(isinstance(m, torch.nn.MaxPool2d) for m in model.network), 3)
        self.assertEqual(model.network[-2].p, 0.3)

    def test_shortcut_preserves_input_and_gradient(self):
        model = create_model("residual").eval()
        blocks = [m for m in model.network if isinstance(m, ResidualBlock)]
        for block, inputs, outputs in zip(blocks, (1, 16, 32), (16, 32, 64), strict=True):
            with self.subTest(channels=outputs):
                for parameter in block.branch.parameters():
                    torch.nn.init.zeros_(parameter)
                x = torch.randn(2, inputs, 8, 10, requires_grad=True)
                out = block(x)
                self.assertEqual(out.shape, (2, outputs, 8, 10))
                torch.testing.assert_close(out[:, :inputs], x)
                self.assertEqual(torch.count_nonzero(out[:, inputs:]).item(), 0)
                out.sum().backward()
                torch.testing.assert_close(x.grad, torch.ones_like(x))


class ActivationTests(unittest.TestCase):
    def test_hidden_activations_and_linear_output(self):
        for name, cls in [("relu", torch.nn.ReLU), ("leaky_relu", torch.nn.LeakyReLU),
                          ("sigmoid", torch.nn.Sigmoid)]:
            for model_name, count in [("improved", 4), ("deep", 5), ("residual", 7)]:
                with self.subTest(model=model_name, activation=name):
                    net = create_model(model_name, activation=name).network
                    self.assertEqual(sum(isinstance(m, cls) for m in net.modules()), count)
                    self.assertIsInstance(net[-1], torch.nn.Linear)
                    self.assertEqual(net[-1].out_features, 1)

    def test_initialization_changes_only_hidden_weights(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            reference = create_model("residual").network
            for init in ("he", "xavier"):
                torch.manual_seed(42)
                net = create_model("residual", init=init).network
                for a, b in zip(reference.modules(), net.modules(), strict=True):
                    if isinstance(b, (torch.nn.Conv2d, torch.nn.Linear)):
                        self.assertEqual(torch.equal(a.weight, b.weight), b is net[-1])
                        self.assertTrue(torch.equal(a.bias, b.bias))

    def test_invalid_choices(self):
        for options in ({"activation": "unknown"}, {"init": "unknown"}):
            with self.assertRaises(ValueError):
                create_model("improved", **options)


class ExperimentTests(unittest.TestCase):
    def test_selection(self):
        self.assertEqual(select_runs("all"), [f"E{i}" for i in range(27)])
        self.assertEqual(select_runs("E0-E2,E2,E13"), ["E0", "E1", "E2", "E13"])
        for value in ("E9-E3", "E27", "E1-", "", "E1,E2,"):
            with self.assertRaises(argparse.ArgumentTypeError):
                select_runs(value)


class OptimizerTests(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(optimizer_options("adam", 0.001), dict(lr=0.001, weight_decay=0.0))
        self.assertEqual(optimizer_options("adamw", 0.001)["weight_decay"], 0.01)
        self.assertEqual(optimizer_options("adamw", 0.001, weight_decay=0)["weight_decay"], 0)
        self.assertEqual(optimizer_options("sgd", 0.01), dict(lr=0.01, weight_decay=0.0, momentum=0.0))

    def test_sgd_momentum_affects_second_step(self):
        weight = torch.nn.Parameter(torch.tensor([1.0]))
        optimizer = OPTIMIZERS["sgd"]([weight], **optimizer_options("sgd", 0.1, momentum=0.9))
        for _ in range(2):
            weight.grad = torch.ones_like(weight)
            optimizer.step()
        torch.testing.assert_close(weight.detach(), torch.tensor([0.71]))

    def test_invalid_options(self):
        for name, decay, momentum in [("adam", -1, None), ("adamw", float("nan"), None),
                                      ("sgd", 0, 1), ("sgd", 0, -0.1), ("adam", 0, 0.9)]:
            with self.subTest(name=name, decay=decay, momentum=momentum), self.assertRaises(ValueError):
                optimizer_options(name, 0.001, decay, momentum)


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.01)

    def test_constant_by_default(self):
        self.assertIsNone(create_scheduler(self.optimizer, "none", 10))

    def test_plateau_resets_on_improvement(self):
        scheduler = create_scheduler(self.optimizer, "plateau", 10)
        for score in [0.7, 0.6, 0.6, 0.8, 0.8, 0.7]:
            scheduler.step(score)
            self.assertEqual(self.optimizer.param_groups[0]["lr"], 0.01)
        scheduler.step(0.7)
        self.assertEqual(self.optimizer.param_groups[0]["lr"], 0.005)

    def test_cosine(self):
        scheduler = create_scheduler(self.optimizer, "cosine", 4)
        for step in range(4):
            self.optimizer.step()
            scheduler.step()
            if step == 1:
                self.assertAlmostEqual(self.optimizer.param_groups[0]["lr"], 0.005)
        self.assertAlmostEqual(self.optimizer.param_groups[0]["lr"], 0.0)


class OverfittingTests(unittest.TestCase):
    def test_persistent_divergence_and_recovery(self):
        history = []
        for train, val, expected in [(0.5, 0.5, False), (0.4, 0.6, False), (0.3, 0.7, True),
                                     (0.2, 0.4, False), (0.3, 0.6, False), (0.4, 0.7, False)]:
            history.append(dict(train_eval_loss=train, val_loss=val))
            self.assertEqual(possible_overfitting(history, 2), expected)

    def test_small_fluctuations(self):
        history = [dict(train_eval_loss=0.5, val_loss=0.5), dict(train_eval_loss=0.4, val_loss=0.501)]
        self.assertFalse(possible_overfitting(history, 1))

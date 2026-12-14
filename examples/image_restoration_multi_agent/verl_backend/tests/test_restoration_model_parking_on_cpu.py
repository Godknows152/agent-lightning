"""CPU-only coverage for the production toolkit import and between-rollout lifecycle."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

class ModelParkingTest(unittest.TestCase):
    def setUp(self):
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
            from restoration_tools.agent_tools import RestorationToolkit

        self.toolkit = RestorationToolkit(models=["scunet"], device="cpu", preload=False, load_iqa=False)
        self.module = torch.nn.Linear(2, 2).eval()
        self.toolkit.models["scunet"] = self.module
        self.toolkit.model_loaded_devices["scunet"] = "cpu"

    def test_round_trip_and_idempotence(self):
        sample = torch.ones(2)
        expected = self.module(sample).detach()
        self.assertEqual(self.toolkit.park_models_on_cpu(), 1)
        self.assertEqual(self.toolkit.park_models_on_cpu(), 0)
        self.assertFalse(self.toolkit.models or self.toolkit.model_loaded_devices)
        self.assertEqual(self.toolkit.resume_models_on_gpu(), 1)
        self.assertEqual(self.toolkit.resume_models_on_gpu(), 0)
        self.toolkit.load_models()
        self.assertIs(self.toolkit.models["scunet"], self.module)
        self.assertFalse(self.module.training)
        torch.testing.assert_close(self.module(sample), expected)

    def test_lazy_load_and_explicit_unload(self):
        self.toolkit.park_models_on_cpu()
        self.assertIs(self.toolkit.load_single_model("scunet"), self.module)
        self.toolkit.park_models_on_cpu()
        self.toolkit.unload_single_model("scunet")
        self.assertEqual(self.toolkit.resume_models_on_gpu(), 0)
        self.toolkit.models["scunet"] = self.module
        self.toolkit.park_models_on_cpu()
        self.toolkit.unload_all_models()
        self.assertEqual(self.toolkit.resume_models_on_gpu(), 0)

    def test_unsupported_wrapper_and_failed_moves_are_not_published(self):
        self.toolkit.models["wrapper"] = object()
        broken = torch.nn.Identity()
        self.toolkit.models["broken"] = broken
        with patch.object(broken, "to", side_effect=RuntimeError("park failure")):
            self.assertEqual(self.toolkit.park_models_on_cpu(), 1)
        with patch.object(self.module, "to", side_effect=RuntimeError("resume failure")):
            self.assertEqual(self.toolkit.resume_models_on_gpu(), 0)
        self.assertFalse(self.toolkit.models or self.toolkit.model_loaded_devices or self.toolkit._parked_models)

    def test_original_device_is_preserved(self):
        self.toolkit.model_loaded_devices["scunet"] = "cpu:1"
        with patch.object(self.module, "to", wraps=self.module.to) as move:
            self.toolkit.park_models_on_cpu()
            self.toolkit.resume_models_on_gpu()
            move.assert_called_with("cpu:1")
        self.assertEqual(self.toolkit.model_loaded_devices, {"scunet": "cpu:1"})

    def test_turbo_unregistered_state(self):
        model = torch.nn.Sequential(torch.nn.Identity())
        model.timesteps = torch.tensor([999])
        model.sched = SimpleNamespace(timesteps=torch.tensor([999]), alphas_cumprod=torch.ones(3))
        model[0].incoming_skip_acts = model[0].current_down_blocks = [torch.ones(1)]
        self.toolkit.models["turbo_rain"] = model
        self.assertEqual(self.toolkit.park_models_on_cpu(), 2)
        self.assertIsNone(model[0].current_down_blocks)
        self.assertIsNone(model[0].incoming_skip_acts)
        self.assertEqual(self.toolkit.resume_models_on_gpu(), 2)
        self.assertEqual(model.timesteps.item(), 999)
        self.assertEqual(model.sched.alphas_cumprod.sum().item(), 3)

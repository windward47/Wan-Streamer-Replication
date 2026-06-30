"""Tests for flow matching components."""

import torch
import pytest

from src.models.flow_matching import (
    LinearFlowScheduler,
    FlowMatchingLoss,
    FlowODESolver,
)


class TestLinearFlowScheduler:
    """Test the linear flow scheduler."""

    def test_interpolate_boundaries(self):
        scheduler = LinearFlowScheduler()
        x0 = torch.tensor([1.0, 2.0, 3.0])
        eps = torch.tensor([0.0, 0.0, 0.0])

        # t=0: should be x0
        xt = scheduler.interpolate(x0, eps, torch.tensor([0.0]))
        assert torch.allclose(xt, x0)

        # t=1: should be eps
        xt = scheduler.interpolate(x0, eps, torch.tensor([1.0]))
        assert torch.allclose(xt, eps)

    def test_interpolate_midpoint(self):
        scheduler = LinearFlowScheduler()
        x0 = torch.tensor([0.0])
        eps = torch.tensor([10.0])

        xt = scheduler.interpolate(x0, eps, torch.tensor([0.3]))
        expected = 0.7 * 0.0 + 0.3 * 10.0  # = 3.0
        assert torch.allclose(xt, torch.tensor([3.0]))

    def test_velocity(self):
        scheduler = LinearFlowScheduler()
        x0 = torch.tensor([2.0])
        eps = torch.tensor([5.0])

        v = scheduler.velocity(x0, eps)
        assert torch.allclose(v, torch.tensor([3.0]))  # 5 - 2

    def test_sample_time_range(self):
        scheduler = LinearFlowScheduler()
        t = scheduler.sample_time(1000, torch.device("cpu"))
        assert t.min() >= 0.0
        assert t.max() <= 1.0
        assert t.shape == (1000,)


class TestFlowODESolver:
    """Test the flow ODE solver."""

    def test_euler_single_step(self):
        solver = FlowODESolver(num_steps=1, method="euler")

        # Model always predicts velocity = -x (pushes towards 0)
        def model_fn(zt_a, zt_v, t, ctx):
            return -zt_a, -zt_v

        z0_a, z0_v = solver.solve(
            model_fn,
            z_shape_audio=(1, 10),
            z_shape_video=(1, 20),
            context={},
            device=torch.device("cpu"),
        )

        # Starting from t=1 with noise, one euler step: z0 = z1 - v*1 = z1 - (-z1) = 2*z1
        # But the model uses the current zt which was just corrected...
        # With one step, dt=1: z0 = z1 - v(z1) = z1 - (-z1) = 2*z1
        # This means it overshoots — expected for 1-step Euler
        assert z0_a.shape == (1, 10)
        assert z0_v.shape == (1, 20)

    def test_euler_solver_output_shape(self):
        """Solver outputs should have the correct shape."""
        solver = FlowODESolver(num_steps=10, method="euler")

        # Model that predicts zero velocity (freezes at initial noise)
        def model_fn(zt_a, zt_v, t, ctx):
            return torch.zeros_like(zt_a), torch.zeros_like(zt_v)

        z0_a, z0_v = solver.solve(
            model_fn,
            z_shape_audio=(2, 10),
            z_shape_video=(2, 20),
            context={},
            device=torch.device("cpu"),
        )

        assert z0_a.shape == (2, 10)
        assert z0_v.shape == (2, 20)

    def test_euler_solver_deterministic(self):
        """Same seed should produce same result."""
        torch.manual_seed(42)
        solver = FlowODESolver(num_steps=5, method="euler")

        def model_fn(zt_a, zt_v, t, ctx):
            return -zt_a, -zt_v

        result1_a, result1_v = solver.solve(
            model_fn, (1, 3), (1, 3), {}, torch.device("cpu"),
        )
        torch.manual_seed(42)
        result2_a, result2_v = solver.solve(
            model_fn, (1, 3), (1, 3), {}, torch.device("cpu"),
        )

        assert torch.allclose(result1_a, result2_a)
        assert torch.allclose(result1_v, result2_v)


class TestFlowMatchingLoss:
    """Test the flow matching loss computation."""

    def test_loss_shape_and_value(self):
        """FlowMatchingLoss generates noise internally, so we test that
        the loss decreases when predictions are closer to true velocities."""
        scheduler = LinearFlowScheduler()
        loss_fn = FlowMatchingLoss(scheduler)

        z0_a = torch.ones(2, 10, 512)
        z0_v = torch.ones(2, 20, 16)
        t = scheduler.sample_time(2, torch.device("cpu"))

        # Good prediction: v = -z0 (pushing noise toward zero, which is correct for ones)
        v_good_a = -z0_a
        v_good_v = -z0_v

        # Bad prediction: random
        v_bad_a = torch.randn_like(z0_a)
        v_bad_v = torch.randn_like(z0_v)

        total_good, _ = loss_fn(
            {"audio_velocities": v_good_a, "video_velocities": v_good_v},
            z0_a, z0_v, t,
        )
        total_bad, _ = loss_fn(
            {"audio_velocities": v_bad_a, "video_velocities": v_bad_v},
            z0_a, z0_v, t,
        )

        # Good prediction should have lower loss than bad prediction
        assert total_good.item() < total_bad.item()

    def test_loss_imperfect_prediction(self):
        scheduler = LinearFlowScheduler()
        loss_fn = FlowMatchingLoss(scheduler)

        z0_a = torch.ones(2, 10, 512)
        z0_v = torch.ones(2, 20, 16)
        t = scheduler.sample_time(2, torch.device("cpu"))

        # Zero prediction (wrong)
        model_out = {
            "audio_velocities": torch.zeros_like(z0_a),
            "video_velocities": torch.zeros_like(z0_v),
        }

        total, losses = loss_fn(model_out, z0_a, z0_v, t)

        # Should be non-zero loss
        assert total.item() > 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

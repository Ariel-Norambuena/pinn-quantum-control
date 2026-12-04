from dataclasses import replace

import numpy as np
import pytest
import torch

from quantum_pinn import TrainingConfig, make_problem, train, validate_qutip
from quantum_pinn.core import TrajectoryPINN


def test_closed_transfer_matches_rabi_solution():
    problem = replace(make_problem("transfer"), collapse_ops=())
    amplitude = np.pi / problem.duration
    metrics = validate_qutip(
        problem, lambda t: np.full((len(t), 1), amplitude), samples=65
    )
    assert metrics["metric"] == "state_transfer_fidelity"
    assert metrics["fidelity"] == pytest.approx(1, abs=1e-8)
    assert metrics["trace_error"] < 1e-8


def test_open_gate_average_fidelity_matches_amplitude_damping():
    base = make_problem("hadamard")
    rate = 0.2
    collapse = np.sqrt(rate) * np.array([[0, 1], [0, 0]], dtype=complex)
    problem = replace(
        base, h0=np.zeros_like(base.h0), collapse_ops=(collapse,), target_gate=np.eye(2)
    )
    metrics = validate_qutip(
        problem, lambda t: np.zeros((len(t), len(problem.control_ops))), samples=65
    )
    eta = np.exp(-rate * problem.duration)
    process_fidelity = (1 + np.sqrt(eta)) ** 2 / 4
    assert metrics["process_fidelity"] == pytest.approx(process_fidelity, abs=1e-8)
    assert metrics["fidelity"] == pytest.approx((2 * process_fidelity + 1) / 3, abs=1e-8)


@pytest.mark.parametrize("case", ["transfer", "lambda", "hadamard", "cx"])
def test_training_and_endpoint_conditions(case):
    problem = make_problem(case)
    result = train(
        problem,
        TrainingConfig(
            steps=2, collocation_points=8, width=8, depth=1, seed=7, device="cpu",
        ),
    )
    endpoints = torch.tensor([0.0, problem.duration], dtype=torch.float64)
    endpoints.requires_grad_(True)
    controls = result.control(endpoints)
    assert torch.equal(controls, torch.zeros_like(controls))
    for channel in range(controls.shape[-1]):
        gradient = torch.autograd.grad(controls[:, channel].sum(), endpoints, retain_graph=True)[0]
        assert torch.equal(gradient, torch.zeros_like(gradient))
    reference = torch.from_numpy(problem.initial_states.copy())
    torch.testing.assert_close(result.trajectory([0.0])[0], reference)
    metrics = validate_qutip(problem, result.control, samples=65)
    assert np.isfinite(metrics["fidelity"])
    assert -1e-9 <= metrics["fidelity"] <= 1 + 1e-9


def test_rejects_wrong_waveform_shape():
    problem = make_problem("lambda")
    with pytest.raises(ValueError, match="finite control amplitudes"):
        validate_qutip(problem, lambda t: np.zeros((len(t), 1)), samples=17)


def test_lambda_bright_reference_is_a_working_seed():
    problem = make_problem("lambda")
    reference = TrajectoryPINN(problem, TrainingConfig(width=8, depth=1, device="cpu"))
    independently_propagated = validate_qutip(problem, reference.control, samples=129)
    assert independently_propagated["fidelity"] == pytest.approx(0.970111, abs=2e-6)

"""Independent QuTiP validation of frozen, densely sampled control waveforms."""

from collections.abc import Callable

import numpy as np
import qutip as qt

from .core import Problem


def _sample_controls(control: Callable, times: np.ndarray, channels: int) -> np.ndarray:
    values = control(times)
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    values = np.asarray(values)
    if np.iscomplexobj(values):
        raise ValueError("Control amplitudes must be real.")
    if channels == 1 and values.shape == times.shape:
        values = values[:, None]
    if values.shape != (len(times), channels) or not np.isfinite(values).all():
        raise ValueError(f"Expected {len(times)} × {channels} finite control amplitudes.")
    return values.astype(np.float64, copy=False)


def validate_qutip(
    problem: Problem,
    control: Callable,
    *,
    samples: int = 1025,
    atol: float = 1e-10,
    rtol: float = 1e-9,
) -> dict:
    """Propagate the supplied controls without using the learned trajectory.

    QuTiP receives a cubic interpolant of the sampled controls. The caller can
    increase `samples` and tighten the solver tolerances to check convergence.
    State-target scores use squared Uhlmann fidelity, which equals target
    population for the pure targets in the examples. Gate targets use average
    gate fidelity over pure inputs of the full model Hilbert space.
    """
    if samples < 5:
        raise ValueError("Use at least five validation samples.")
    if not (np.isfinite(atol) and np.isfinite(rtol) and atol > 0 and rtol > 0):
        raise ValueError("Solver tolerances must be positive and finite.")

    times = np.linspace(0.0, problem.duration, samples)
    amplitudes = _sample_controls(control, times, len(problem.control_ops))
    terms = [qt.Qobj(problem.h0)]
    for channel, operator in enumerate(problem.control_ops):
        coefficients = qt.coefficient(amplitudes[:, channel], tlist=times, order=3)
        terms.append([qt.Qobj(operator), coefficients])
    hamiltonian = qt.QobjEvo(terms)
    collapse_ops = [qt.Qobj(operator) for operator in problem.collapse_ops]
    options = {
        "method": "dop853",
        "atol": atol,
        "rtol": rtol,
        "max_step": 2 * (times[1] - times[0]),
        "nsteps": 100_000,
        "normalize_output": False,
        "progress_bar": "",
    }
    span = [0.0, float(problem.duration)]
    common = {
        "solver": "QuTiP DOP853",
        "samples": samples,
        "atol": atol,
        "rtol": rtol,
        "peak_abs_controls": np.abs(amplitudes).max(axis=0).tolist(),
    }
    if problem.target_gate is not None:
        channel = qt.propagator(hamiltonian, span, c_ops=collapse_ops, options=options)[-1]
        target = qt.Qobj(problem.target_gate)
        return {
            **common,
            "metric": "average_gate_fidelity",
            "fidelity": float(np.real(qt.average_gate_fidelity(channel, target))),
            "process_fidelity": float(np.real(qt.process_fidelity(channel, target))),
        }

    scores = []
    trace_error = 0.0
    min_eigenvalue = np.inf
    for initial, target in zip(problem.initial_states, problem.target_states, strict=True):
        solved = qt.mesolve(
            hamiltonian,
            qt.Qobj(initial),
            span,
            c_ops=collapse_ops,
            options={**options, "store_final_state": True},
        )
        final = solved.final_state
        if np.isclose(np.trace(target @ target), 1.0):
            score = np.trace(target @ final.full()).real
        else:
            score = qt.fidelity(qt.Qobj(target), final) ** 2
        scores.append(float(score))
        trace_error = max(trace_error, abs(float(final.tr().real) - 1.0))
        final_array = final.full()
        min_eigenvalue = min(
            min_eigenvalue,
            float(np.linalg.eigvalsh((final_array + final_array.conj().T) / 2).min()),
        )
    return {
        **common,
        "metric": "state_transfer_fidelity",
        "fidelity": float(np.mean(scores)),
        "per_input_fidelity": scores,
        "trace_error": trace_error,
        "min_final_eigenvalue": min_eigenvalue,
    }

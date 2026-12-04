"""Small, self-contained trajectory-residual PINNs for quantum control.

All examples use hbar=1 and normalized angular-frequency/time units.  They are
illustrative problems, not reproductions of an experimental calibration.  The
network learns density trajectories and common bounded controls; a separately
integrated channel, rather than the network trajectory, must assess a pulse.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class Problem:
    """Hamiltonian H=h0+sum_k u_k(t)*control_ops[k] and Lindblad jumps.

    ``initial_states`` and ``target_states`` are arrays of density matrices.
    Collapse operators include sqrt(rate), with D[L]rho=LrhoL^dagger
    -{L^dagger L,rho}/2.  Gate examples use 2*d probe states from the
    computational and Fourier mutually unbiased bases, with shared controls.
    """

    name: str
    label: str
    h0: np.ndarray
    control_ops: np.ndarray
    initial_states: np.ndarray
    target_states: np.ndarray
    duration: float
    amplitude_bounds: np.ndarray
    target_gate: np.ndarray | None = None
    collapse_ops: tuple[np.ndarray, ...] = ()
    control_labels: tuple[str, ...] = ()
    state_labels: tuple[str, ...] = ()
    scope: str = "Illustrative normalized model; no experimental calibration."
    time_unit: str = "inverse reference angular frequency"
    frequency_unit: str = "reference angular frequency (radians per time unit)"
    description: str = ""
    model_notes: tuple[str, ...] = ()

    @property
    def dimension(self) -> int:
        return int(self.h0.shape[0])

    @property
    def n_controls(self) -> int:
        return int(self.control_ops.shape[0])

    @property
    def n_states(self) -> int:
        return int(self.initial_states.shape[0])

    @property
    def is_gate(self) -> bool:
        return self.target_gate is not None


def _ket(d: int, i: int) -> np.ndarray:
    return np.eye(d, dtype=np.complex128)[:, i]


def _density(v: np.ndarray) -> np.ndarray:
    return np.outer(v, v.conj())


def _gate_probes(gate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = len(gate)
    fourier = np.exp(2j * np.pi * np.outer(np.arange(d), np.arange(d)) / d)
    fourier /= np.sqrt(d)
    vectors = np.concatenate((np.eye(d, dtype=np.complex128), fourier), axis=1)
    initial = np.stack([_density(v) for v in vectors.T])
    target = np.stack([gate @ rho @ gate.conj().T for rho in initial])
    return initial, target


def make_problem(name: str) -> Problem:
    """Return ``transfer``, ``lambda``, ``hadamard``, or ``cx``.

    Coefficients here are angular frequencies, including every factor of 1/2.
    The CX convention is |00>,|01>,|10>,|11>, first qubit controlling second.
    """
    name = name.lower().strip()
    identity = np.eye(2, dtype=np.complex128)
    x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    z = np.diag([1, -1]).astype(np.complex128)
    lower = np.array([[0, 1], [0, 0]], dtype=np.complex128)

    if name == "transfer":
        initial = _density(_ket(2, 0))[None]
        target = _density(_ket(2, 1))[None]
        return Problem(
            name, "Dissipative two-level population transfer",
            np.zeros((2, 2), dtype=np.complex128), np.stack([x / 2]),
            initial, target, 2.0, np.array([4.0]),
            collapse_ops=(np.sqrt(0.02) * lower, np.sqrt(0.01) * z),
            control_labels=("Omega",), state_labels=("|0> to |1>",),
            description="H=Omega(t) X/2; target excited-state population.",
            model_notes=("Amplitude-decay rate 0.02; coherence dephasing rate 0.02.",
                         "With L=sqrt(0.01) Z, pure coherence decays at rate 0.02.",
                         "Dissipation can prevent perfect transfer."),
        )
    if name == "lambda":
        e0, e1, e2 = [_ket(3, j) for j in range(3)]
        pump = (np.outer(e2, e0) + np.outer(e0, e2)) / 2
        stokes = (np.outer(e2, e1) + np.outer(e1, e2)) / 2
        return Problem(
            name, "Open three-level Lambda transfer",
            np.diag([0.0, 0.0, 0.2]).astype(np.complex128),
            np.stack([pump, stokes]), _density(e0)[None], _density(e1)[None],
            4.0, np.array([6.0, 6.0]),
            collapse_ops=(np.sqrt(0.02) * np.outer(e0, e2),
                          np.sqrt(0.02) * np.outer(e1, e2),
                          np.sqrt(0.002) * _density(e0),
                          np.sqrt(0.002) * _density(e1)),
            control_labels=("Omega_p", "Omega_s"),
            state_labels=("|0> to |1>",),
            description="H=0.2 |2><2|+(Omega_p |2><0|+Omega_s |2><1|+h.c.)/2.",
            model_notes=("Two spontaneous-emission branches have rate 0.02 each.",
                         "Ground-state projector jumps have coefficient sqrt(0.002).",
                         "Default initialization is a balanced bright-state area pulse and its analytic density trajectory, not a fitted solution.",
                         "The seed is exact only in the resonant, dissipation-free limit; training uses the full stated model."),
        )
    if name == "hadamard":
        gate = (x + z) / np.sqrt(2)
        initial, target = _gate_probes(gate)
        return Problem(
            name, "One-qubit Hadamard gate", -0.25 * z,
            np.stack([x / 2, y / 2]), initial, target, 2.0,
            np.array([4.0, 4.0]), target_gate=gate,
            control_labels=("Omega_x", "Omega_y"),
            description="H=-0.25 Z+Omega_x(t) X/2+Omega_y(t) Y/2.",
            model_notes=("Closed unitary model; global gate phase is irrelevant.",
                         "Four density probes: computational and Fourier bases."),
        )
    if name == "cx":
        gate = np.array([[1, 0, 0, 0], [0, 1, 0, 0],
                         [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128)
        initial, target = _gate_probes(gate)
        return Problem(
            name, "Two-qubit controlled-X gate", 0.5 * np.kron(z, z),
            np.stack([np.kron(x, identity) / 2, np.kron(y, identity) / 2,
                      np.kron(identity, x) / 2, np.kron(identity, y) / 2]),
            initial, target, 4.0, np.full(4, 4.0), target_gate=gate,
            control_labels=("Omega_x1", "Omega_y1", "Omega_x2", "Omega_y2"),
            description="H=0.5 ZZ+sum_j[Omega_xj(t) X_j+Omega_yj(t) Y_j]/2.",
            model_notes=("Closed unitary model with four independent local controls.",
                         "Eight density probes: computational and Fourier bases.",
                         "All local rotations are included in the optimized pulse."),
        )
    raise ValueError(f"Unknown problem {name!r}; choose transfer, lambda, hadamard, or cx.")


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 1000
    collocation_points: int = 64
    width: int = 48
    depth: int = 3
    learning_rate: float = 0.002
    seed: int = 7
    device: str = "auto"
    physics_weight: float = 1.0
    terminal_weight: float = 10.0
    positivity_weight: float = 1.0
    gradient_clip: float = 10.0
    control_initialization: str = "auto"

    def __post_init__(self) -> None:
        for key in ("steps", "collocation_points", "width", "depth"):
            value = getattr(self, key)
            minimum = 3 if key == "collocation_points" else 1
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}.")
        for key in ("learning_rate", "physics_weight", "terminal_weight",
                    "positivity_weight", "gradient_clip"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive.")
        if self.control_initialization not in {"auto", "random", "lambda_bright"}:
            raise ValueError("control_initialization must be auto, random, or lambda_bright.")


def resolve_device(requested: str) -> torch.device:
    """Only 'auto' may silently select CPU when CUDA is unavailable."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Supported devices are cpu, cuda[:index], and auto.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device index {device.index} is unavailable.")
    return device


def _traceless_hermitian_basis(d: int) -> np.ndarray:
    """Hilbert-Schmidt orthonormal, real coordinates for Hermitian matrices."""
    basis = []
    for i in range(d):
        for j in range(i + 1, d):
            real = np.zeros((d, d), dtype=np.complex128)
            real[i, j] = real[j, i] = 1 / np.sqrt(2)
            imag = np.zeros_like(real)
            imag[i, j], imag[j, i] = -1j / np.sqrt(2), 1j / np.sqrt(2)
            basis.extend((real, imag))
    for length in range(1, d):
        diagonal = np.zeros(d)
        diagonal[:length], diagonal[length] = 1, -length
        basis.append(np.diag(diagonal / np.sqrt(length * (length + 1))))
    return np.stack(basis)


class TrajectoryPINN(nn.Module):
    """Time-only MLP with shared control and density-trajectory heads.

    rho(0)=rho0, trace=1 and Hermiticity are exact.  Positivity is penalized,
    not guaranteed by this ansatz.  Independent physical propagation is required.
    The default Lambda model uses an explicit analytic resonant bright-state
    density as its reference, plus the learned correction.  Other problems use
    the constant initial density as reference; ``control_initialization=random``
    also selects this unseeded reference for Lambda.
    """

    def __init__(self, problem: Problem, config: TrainingConfig):
        super().__init__()
        self.duration = float(problem.duration)
        self.n_states = problem.n_states
        self.dimension = problem.dimension
        layers: list[nn.Module] = []
        for layer in range(config.depth):
            layers.extend((nn.Linear(1 if layer == 0 else config.width, config.width,
                                     dtype=torch.float64), nn.Tanh()))
        self.trunk = nn.Sequential(*layers)
        self.state_head = nn.Linear(config.width, problem.n_states * (problem.dimension**2 - 1), dtype=torch.float64)
        self.control_head = nn.Linear(config.width, problem.n_controls, dtype=torch.float64)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.state_head.weight, std=0.02)
        nn.init.normal_(self.control_head.weight, std=0.1)
        self.control_initialization: dict[str, Any] = {"method": "random"}
        self._bright_seed = False
        use_bright_seed = (config.control_initialization == "lambda_bright"
                           or (config.control_initialization == "auto" and problem.name == "lambda"))
        if use_bright_seed:
            if problem.name != "lambda" or problem.n_controls != 2 or problem.dimension != 3:
                raise ValueError("lambda_bright initialization requires the two-control Lambda problem.")
            # With equal resonant drives, |B>=(|0>+|1>)/sqrt(2) couples to
            # |2> with Rabi rate sqrt(2)*Omega.  An area int Omega dt=pi*sqrt(2)
            # reverses |B> while leaving |D> unchanged, hence |0> -> -|1>.
            # int_0^1 16*s^2*(1-s)^2 ds=8/15.  This analytic seed deliberately
            # ignores detuning and dissipation; both enter the training residual.
            peak = math.pi * math.sqrt(2) / (problem.duration * (8 / 15))
            fractions = peak / np.asarray(problem.amplitude_bounds)
            if np.any(fractions >= 1) or np.any(fractions <= 0):
                raise ValueError("The balanced bright-state seed exceeds the pulse amplitude bounds.")
            with torch.no_grad():
                nn.init.zeros_(self.control_head.weight)
                self.control_head.bias.copy_(torch.as_tensor(np.arctanh(fractions), dtype=torch.float64))
                nn.init.zeros_(self.state_head.weight)
                nn.init.zeros_(self.state_head.bias)
            self._bright_seed = True
            self.control_initialization = {
                "method": "lambda_bright", "physical_peak_per_channel": peak,
                "area_per_channel": math.pi * math.sqrt(2),
                "derivation": "balanced resonant bright-state 2pi rotation; envelope integral=8T/15",
                "fitted_to_validation": False,
                "trajectory_initialization": "analytic resonant bright-state unitary, plus initially zero learned correction",
                "scope": "exact only for zero detuning and zero dissipation; seed, not final solution",
            }
        self.register_buffer("rho0", torch.as_tensor(problem.initial_states, dtype=torch.complex128))
        self.register_buffer("basis", torch.as_tensor(_traceless_hermitian_basis(problem.dimension), dtype=torch.complex128))
        self.register_buffer("bounds", torch.as_tensor(problem.amplitude_bounds, dtype=torch.float64))
        if self._bright_seed:
            bright = np.array([1, 1, 0], dtype=np.complex128) / np.sqrt(2)
            excited = _ket(3, 2)
            generator = np.outer(bright, excited) + np.outer(excited, bright)
            self.register_buffer("bright_generator", torch.as_tensor(generator, dtype=torch.complex128))
            self.register_buffer("bright_projector", torch.as_tensor(generator @ generator, dtype=torch.complex128))

    def _times(self, t: Any) -> torch.Tensor:
        return torch.as_tensor(t, device=self.bounds.device, dtype=self.bounds.dtype).reshape(-1, 1)

    def control(self, t: Any) -> torch.Tensor:
        t = self._times(t)
        s = t / self.duration
        envelope = 16 * s.square() * (1 - s).square()
        features = self.trunk(2 * s - 1)
        return self.bounds * envelope * torch.tanh(self.control_head(features))

    def trajectory(self, t: Any) -> torch.Tensor:
        t = self._times(t)
        s = t / self.duration
        coordinates = self.state_head(self.trunk(2 * s - 1))
        coordinates = coordinates.reshape(-1, self.n_states, self.dimension**2 - 1)
        correction = torch.einsum("nka,aij->nkij", coordinates.to(self.basis.dtype), self.basis)
        base = self.rho0[None]
        if self._bright_seed:
            # The envelope's normalized accumulated area is the quintic
            # 10s^3-15s^4+6s^5.  This fixed analytic prior is not an ODE
            # solution of the actual detuned, dissipative training problem.
            angle = math.pi * (10 * s**3 - 15 * s**4 + 6 * s**5)
            unitary = (torch.eye(3, device=self.basis.device, dtype=self.basis.dtype)[None]
                       + (torch.cos(angle) - 1)[:, :, None] * self.bright_projector
                       - 1j * torch.sin(angle)[:, :, None] * self.bright_generator)
            base = unitary[:, None] @ self.rho0[None] @ unitary[:, None].mH
        return base + s[:, :, None, None] * correction

    def forward(self, t: Any) -> torch.Tensor:
        return self.trajectory(t)


def lindblad_rhs(rho: torch.Tensor, hamiltonian: torch.Tensor,
                 collapse_ops: tuple[torch.Tensor, ...] = ()) -> torch.Tensor:
    """Batched master equation, rho shape (time,probe,d,d), H (time,d,d)."""
    hamiltonian = hamiltonian[:, None]
    rhs = -1j * (hamiltonian @ rho - rho @ hamiltonian)
    for jump in collapse_ops:
        adjoint = jump.mH
        gram = adjoint @ jump
        rhs = rhs + jump @ rho @ adjoint - (gram @ rho + rho @ gram) / 2
    return rhs


@dataclass
class TrainingResult:
    problem: Problem
    config: TrainingConfig
    model: TrajectoryPINN
    history: list[dict[str, float | int]]
    device: str
    elapsed_seconds: float
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def control(self, t: Any) -> torch.Tensor:
        """Return physical controls, shape (number_of_times,number_of_controls)."""
        return self.model.control(t)

    def trajectory(self, t: Any) -> torch.Tensor:
        """Return learned densities; these are not independent validation data."""
        return self.model.trajectory(t)


def train(problem: Problem, config: TrainingConfig | None = None) -> TrainingResult:
    """Adam training of actual time-derivative Lindblad residuals.

    Forward-mode JVP differentiates every trajectory output with respect to
    physical time in one call.  Reverse mode then differentiates the total loss
    with respect to model parameters.  All probes share one pulse.  No ODE
    propagation is substituted for the PINN during training.
    """
    config = config or TrainingConfig()
    device = resolve_device(config.device)
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    model = TrajectoryPINN(problem, config).to(device=device)
    h0 = torch.as_tensor(problem.h0, device=device, dtype=torch.complex128)
    operators = torch.as_tensor(problem.control_ops, device=device, dtype=torch.complex128)
    target = torch.as_tensor(problem.target_states, device=device, dtype=torch.complex128)
    jumps = tuple(torch.as_tensor(c, device=device, dtype=torch.complex128) for c in problem.collapse_ops)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    history: list[dict[str, float | int]] = []
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    for step in range(config.steps):
        optimizer.zero_grad(set_to_none=True)
        n_interior = config.collocation_points - 2
        interior = (torch.arange(n_interior, device=device, dtype=torch.float64)
                    + torch.rand(n_interior, device=device, dtype=torch.float64)) / n_interior
        times = problem.duration * torch.cat((torch.zeros(1, device=device), interior,
                                              torch.ones(1, device=device))).reshape(-1, 1)
        rho, derivative = torch.func.jvp(model.trajectory, (times,), (torch.ones_like(times),))
        controls = model.control(times)
        hamiltonian = h0[None] + torch.einsum("nc,cij->nij", controls.to(operators.dtype), operators)
        residual = derivative - lindblad_rhs(rho, hamiltonian, jumps)
        physics = problem.duration**2 * residual.abs().square().mean()
        final = model.trajectory([problem.duration])[0]
        terminal = (final - target).abs().square().mean()
        eigenvalues = torch.linalg.eigvalsh(rho)
        positivity = torch.relu(-eigenvalues).square().mean()
        loss = (config.physics_weight * physics + config.terminal_weight * terminal
                + config.positivity_weight * positivity)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"Non-finite training loss at step {step}.")
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        if not bool(torch.isfinite(gradient_norm)):
            raise FloatingPointError(f"Non-finite gradient at step {step}.")
        optimizer.step()
        history.append({"step": step + 1, "loss": float(loss.detach().cpu()),
                        "physics_loss": float(physics.detach().cpu()),
                        "terminal_loss": float(terminal.detach().cpu()),
                        "positivity_loss": float(positivity.detach().cpu()),
                        "gradient_norm": float(gradient_norm.detach().cpu())})
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    model.eval()
    with torch.no_grad():
        check_times = torch.linspace(0, problem.duration, 257, device=device, dtype=torch.float64)
        checked = model.trajectory(check_times)
        diagnostics = {
            "dtype": "float64 / complex128", "trajectory_is_independently_validated": False,
            "control_initialization": model.control_initialization,
            "minimum_learned_eigenvalue": float(torch.linalg.eigvalsh(checked).min().cpu()),
            "maximum_learned_trace_error": float((checked.diagonal(dim1=-2, dim2=-1).sum(-1) - 1).abs().max().cpu()),
            "collocation_sampling": "stratified random interior, plus both endpoints; resampled each step",
            "physics_loss_normalization": "T^2 mean over time, probes, and matrix entries of |rho_dot-L(rho)|^2",
            "terminal_loss_normalization": "mean over probes and matrix entries of |rho(T)-rho_target|^2",
            "gate_training_probes": 2 * problem.dimension if problem.is_gate else None,
            "positivity": "penalized, not guaranteed; validate pulses with an independent solver",
        }
    return TrainingResult(problem, config, model, history, str(device), elapsed, diagnostics)


__all__ = ["Problem", "TrainingConfig", "TrainingResult", "TrajectoryPINN",
           "make_problem", "train", "resolve_device", "lindblad_rhs"]

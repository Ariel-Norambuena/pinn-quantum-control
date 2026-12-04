"""Train a teaching problem and validate its delivered controls with QuTiP.

Run from the repository root, for example:
    python -m examples.run_example --problem transfer --steps 400 --plot
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import time

import torch

from quantum_pinn import TrainingConfig, make_problem, train, validate_qutip


def _positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def _jsonable(value):
    """Preserve numeric validation output without relying on a JSON extension."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, torch.Tensor):
        return _jsonable(value.detach().cpu().tolist())
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unexpected report value: {type(value).__name__}")


def _plot(problem, times, controls, history, output):
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("Optional plots require: python -m pip install matplotlib") from error
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for channel in range(controls.shape[1]):
        axes[0].plot(times, controls[:, channel], label=rf"$u_{{{channel}}}(t)$")
    axes[0].set(xlabel="Time (normalized units)",
                ylabel="Control angular frequency (normalized units)",
                title="Delivered control functions")
    axes[0].legend(frameon=False)
    if history:
        steps = [row.get("step", index + 1) for index, row in enumerate(history)]
        for key in ("loss", "physics_loss", "terminal_loss", "positivity_loss"):
            if all(key in row for row in history):
                values = [float(row[key]) for row in history]
                axes[1].plot(steps, values, label=key.replace("_", " "))
        # A symmetric logarithmic scale also represents exact zero penalties.
        axes[1].set_yscale("symlog", linthresh=1e-12)
        axes[1].legend(frameon=False, fontsize=8)
    else:
        axes[1].text(.5, .5, "No recorded history", ha="center", va="center",
                     transform=axes[1].transAxes)
    axes[1].set(xlabel="Training step", ylabel="Loss",
                title="Training diagnostics")
    for axis in axes:
        axis.grid(alpha=.18)
    fig.suptitle(f"{problem.label}: losses and controls; fidelity comes from QuTiP")
    fig.savefig(output / "training_and_controls.png", dpi=160)
    plt.close(fig)


def main(default_problem=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if default_problem is None:
        parser.add_argument("--problem", choices=("transfer", "lambda", "hadamard", "cx"),
                            default="transfer")
    else:
        parser.set_defaults(problem=default_problem)
    parser.add_argument("--steps", type=_positive_int, default=400)
    parser.add_argument("--collocation-points", type=_positive_int, default=96)
    parser.add_argument("--width", type=_positive_int, default=32)
    parser.add_argument("--depth", type=_positive_int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--control-initialization", choices=("auto", "random", "lambda_bright"),
                        default="auto")
    parser.add_argument("--device", default="auto", help="auto, cpu, or a supported PyTorch device")
    parser.add_argument("--samples", type=_positive_int, default=401)
    parser.add_argument("--validation-samples", type=_positive_int, default=1025)
    parser.add_argument("--validation-rtol", type=float, default=1e-9)
    parser.add_argument("--validation-atol", type=float, default=1e-10)
    parser.add_argument("--output", type=Path,
                        help="Output directory; default: outputs/<problem>")
    parser.add_argument("--plot", action="store_true", help="Write an optional Matplotlib diagnostic")
    args = parser.parse_args()
    if args.collocation_points < 3:
        parser.error("--collocation-points must be at least 3")
    if args.samples < 2:
        parser.error("--samples must be at least 2")
    if args.validation_samples < 5:
        parser.error("--validation-samples must be at least 5")
    if not 0 < args.learning_rate < float("inf"):
        parser.error("--learning-rate must be finite and positive")
    if not all(0 < value < float("inf") for value in
               (args.validation_rtol, args.validation_atol)):
        parser.error("validation tolerances must be finite and positive")

    problem = make_problem(args.problem)
    config = TrainingConfig(
        steps=args.steps, collocation_points=args.collocation_points,
        width=args.width, depth=args.depth, learning_rate=args.learning_rate,
        seed=args.seed, device=args.device, control_initialization=args.control_initialization,
    )
    started = time.perf_counter()
    result = train(problem, config)
    training_seconds = time.perf_counter() - started
    started = time.perf_counter()
    validation = validate_qutip(problem, result.control, samples=args.validation_samples,
                                rtol=args.validation_rtol, atol=args.validation_atol)
    validation_seconds = time.perf_counter() - started
    times = torch.linspace(0, float(problem.duration), args.samples, dtype=torch.float64)
    with torch.no_grad():
        values = result.control(times).detach().cpu()
    if values.ndim != 2 or values.shape[0] != args.samples:
        raise RuntimeError("control(t) must return a tensor of shape (number of times, channels)")
    if not bool(torch.isfinite(values).all()):
        raise RuntimeError("The trained waveform contains nonfinite values; inspect the training settings")

    output = args.output or Path("outputs") / args.problem
    output.mkdir(parents=True, exist_ok=True)
    history = _jsonable(result.history)
    report = {
        "problem": problem.name, "label": problem.label, "scope": problem.scope,
        "duration": float(problem.duration), "time_unit": problem.time_unit,
        "frequency_unit": problem.frequency_unit, "configuration": asdict(config),
        "training_device": str(result.device), "training_seconds": training_seconds,
        "validation_seconds": validation_seconds, "validation": _jsonable(validation),
        "history": history,
        "control_sampling": {"points": args.samples, "purpose": "display and CSV export only"},
        "endpoint_amplitudes": values[[0, -1]].tolist(),
        "warning": "Illustrative model and finite optimization budget; this is not a hardware calibration.",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    with (output / "controls.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time"] + [f"u_{channel}" for channel in range(values.shape[1])])
        writer.writerows([[float(t)] + row for t, row in zip(times, values.tolist())])
    if args.plot:
        _plot(problem, times.numpy(), values.numpy(), history, output)
    print(f"{problem.label} | device={result.device}")
    print(json.dumps(_jsonable(validation), indent=2, allow_nan=False))
    print(f"Saved report and sampled controls to {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

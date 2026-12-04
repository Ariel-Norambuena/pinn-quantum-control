"""Run a small control example and report independent QuTiP metrics."""

import argparse
import json
from pathlib import Path

from . import TrainingConfig, make_problem, train, validate_qutip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem", choices=("transfer", "lambda", "hadamard", "cx"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--collocation-points", type=int, default=48)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--control-initialization", choices=("auto", "random", "lambda_bright"), default="auto",
        help="Automatic initialization uses a resonant bright-state reference for the Lambda case.",
    )
    parser.add_argument("--validation-samples", type=int, default=1025)
    parser.add_argument("--output", type=Path, help="Optional path for the JSON report.")
    args = parser.parse_args()
    problem = make_problem(args.problem)
    config = TrainingConfig(
        steps=args.steps,
        collocation_points=args.collocation_points,
        width=args.width,
        depth=args.depth,
        learning_rate=args.learning_rate,
        seed=args.seed,
        device=args.device,
        control_initialization=args.control_initialization,
    )
    result = train(problem, config)
    report = {
        "problem": problem.name,
        "duration": problem.duration,
        "time_unit": problem.time_unit,
        "training_device": str(result.device),
        "seed": args.seed,
        "steps": args.steps,
        "control_initialization": args.control_initialization,
        "validation": validate_qutip(problem, result.control, samples=args.validation_samples),
    }
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()

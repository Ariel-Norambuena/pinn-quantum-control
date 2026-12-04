# Quantum PINN tutorials

These small, self-contained models teach joint learning of a density trajectory
and its controls under the Lindblad equation, followed by independent numerical
validation. They do not reproduce a published device experiment.

1. [Install and select CPU or GPU](00_installation.md)
2. [Qubit population transfer](01_state_transfer.md)
3. [Lambda transfer with dephasing](02_lambda_transfer.md)
4. [Hadamard: learn a gate rather than one state](03_gate_control.md)
5. [Advanced CX control](04_advanced_cx.md)
6. [Validation, reproducibility, and limitations](05_validation_and_limits.md)

All scripts use the public API:

```python
from quantum_pinn import make_problem, train, validate_qutip, TrainingConfig

problem = make_problem("transfer")
result = train(problem, TrainingConfig(
    steps=400, collocation_points=96, width=32, depth=2,
    learning_rate=2e-3, seed=7, device="auto",
))
metrics = validate_qutip(problem, result.control)
print(metrics)
```

Increase the budget and inspect validation before drawing a physical conclusion.
Keep model changes and optimizer changes separate when comparing experiments.

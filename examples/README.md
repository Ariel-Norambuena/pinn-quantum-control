# Runnable examples

Install the package from the repository root first. See
[installation](../tutorials/00_installation.md), including CPU and GPU choices.

```sh
python -m examples.qubit_transfer --steps 400 --plot
python -m examples.lambda_transfer --steps 800 --plot
python -m examples.hadamard_gate --steps 1200 --plot
python -m examples.cx_gate --steps 2000 --plot
```

These are starting budgets for exploration, not promised convergence thresholds.
CX is an advanced, larger optimization problem. Start with population transfer.
The generic entry point accepts the same options:

```sh
python -m examples.run_example --problem hadamard --steps 1200 --seed 19 --device cpu
```

For an installation smoke check, use a tiny budget:

```sh
python -m examples.qubit_transfer --steps 2 --collocation-points 8 --width 8 --depth 1
```

That command checks execution, not successful control. Run from the repository
root, or use the corresponding `python examples/qubit_transfer.py` entry point.
Each run writes `outputs/<problem>/report.json` and `controls.csv`; use `--output`
to retain separate seeds. `--plot` additionally needs Matplotlib and produces
`training_and_controls.png`. Running again in the same output directory replaces
those files.

The report preserves the complete independent QuTiP validation and training
history. The CSV samples the returned continuous controls for inspection. QuTiP
uses a separate, denser sample grid with cubic interpolation, defaulting to 1025
points. Adjust `--validation-samples`, `--validation-rtol`, and
`--validation-atol` to check that approximation. The units
are the model's `time_unit` and `frequency_unit`, recorded in the report. Controls
are angular frequencies, so a cyclic-frequency value requires the corresponding
factor of `2*pi`.

No private manuscript data, pretrained weights, or measured device calibrations
are included in these examples.

# Validation, reproducibility, and limitations

## What each output means

- `history` contains the training objective and its component penalties.
- `result.trajectory(t)` is the learned density-trajectory surrogate. Finite
  residual and positivity penalties do not certify physicality at every time.
- `result.control(t)` is the returned continuous physical control waveform.
- `validate_qutip(problem, result.control)` propagates that control independently
  using a cubic interpolant of a separate dense sample grid. It reports a metric
  appropriate to the state or gate task.
- `controls.csv` is a display/export sample of the callable. A DAC with a hold,
  filter, bandwidth limit, or timing grid delivers a different waveform.

The training model uses normalized units with `hbar=1`. Read `time_unit` and
`frequency_unit` rather than assuming nanoseconds or MHz. Rescaling units must
preserve the dimensionless products in the Hamiltonian and dissipator.

## Checks before making a claim

Inspect more than one initialization. Retain failures and distinguish optimizer
variability from experimental uncertainty. Change collocation resolution and
independent solver tolerances separately. A useful pulse should retain its score
when the validation grid and solver tolerances are refined. For a fixed trained
`result`, compare, for example:

```python
coarse = validate_qutip(problem, result.control, samples=1025, rtol=1e-9, atol=1e-10)
fine = validate_qutip(problem, result.control, samples=2049, rtol=1e-10, atol=1e-11)
print(abs(fine["fidelity"] - coarse["fidelity"]))
```

This checks both interpolation and solver resolution. The number of CSV samples
does not set either of these validation controls.

For open-system controls, check trace, Hermiticity, and positivity diagnostics
alongside the target overlap when available. An unphysical learned density matrix
can produce a misleading training objective even though independent Lindblad
propagation remains physical. A positivity penalty is not an exact positivity
parametrization.

QuTiP supports callable time-dependent coefficients as well as sampled
coefficients with interpolation. Those representations are different numerical
models. Keep the representation fixed and use an integration step that resolves
the shortest pulse features. See the official
[time-dependent dynamics guide](https://qutip.readthedocs.io/en/stable/guide/dynamics/dynamics-time.html).

## Scope

These examples demonstrate physics-informed optimization on small illustrative
models. A fixed finite neural network has finite capacity; an approximation
theorem does not guarantee a particular width, training convergence, reachability,
or gate fidelity. Smooth bounded controls can still have bandwidth demands that
require a separate hardware model.

The examples do not establish experimental performance, universal optimizer
superiority, non-Markovian noise robustness, or a quantum speed limit. A meaningful
method comparison fixes the model, target, duration, constraints, initializations,
metric, and validation convention, then reports realized computational work.
All code and small model definitions in this teaching suite are newly authored;
no private project data or pretrained weights are required.

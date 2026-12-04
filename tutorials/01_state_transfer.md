# Qubit population transfer

Start with one input state and one target state. The task is to deliver a control
that transfers that population within the fixed model duration. This is a state
control task, so success for this one input does not establish a quantum gate.

In the default normalized model, the target is `|0> -> |1>`, the duration is
`T=2`, and `H(t)=u(t)X/2` with amplitude bound `4`. The jumps are
`sqrt(0.02)|0><1|` and `sqrt(0.01)Z`, representing amplitude decay and dephasing.
The latter damps coherence at rate `0.02` in this convention. Dissipation can
prevent perfect transfer even with a well-optimized pulse.

```sh
python -m examples.qubit_transfer --steps 400 --seed 7 --device cpu --plot
```

`make_problem("transfer")` supplies the Hamiltonian, control operators, initial
and target density operators, duration, and amplitude bounds. Inspect the model
directly when changing conventions:

```python
from quantum_pinn import make_problem
problem = make_problem("transfer")
print(problem.label, problem.scope)
print(problem.h0, problem.control_ops)
print(problem.initial_states, problem.target_states)
print(problem.duration, problem.time_unit, problem.frequency_unit)
```

Training jointly adjusts a neural state trajectory and the shared control
functions. The control ansatz is

$$
\displaystyle{u_j(t)=A_j\,16s^2(1-s)^2\tanh N_j(s),\qquad s=t/T.}
$$

It enforces the amplitude bound and zero value and first derivative at both
endpoints. These are imposed model constraints. They do not follow from a
general approximation theorem or a sampled curve.

Open `outputs/transfer/report.json`. The validation fidelity comes from QuTiP
propagation of the learned control from the specified initial state. The training
loss measures the optimization surrogate. A small loss and a successful optimizer
exit require a separate dynamical check.

Try seeds `7`, `19`, and `31` using distinct `--output` directories. Next vary
the number of collocation points while preserving the physical task. Compare the
independent validation, not only the final training losses. The sampled waveform
in `controls.csv` is convenient for display; directly holding those samples would
define a different delivered waveform that needs its own validation.

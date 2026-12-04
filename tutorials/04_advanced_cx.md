# Advanced CX control

The optional CX example extends shared-input training to a two-qubit model with
a four-dimensional logical space. It is substantially larger than the qubit
transfer example and can require more optimization work.

The illustrative drift is `0.5 Z tensor Z`. Four independent local drives enter
as `(u_x1 X1+u_y1 Y1+u_x2 X2+u_y2 Y2)/2`, with bound `4` per channel and
normalized duration `T=4`. The target uses the ordering `|00>,|01>,|10>,|11>`;
the first qubit controls the second.

```sh
python -m examples.cx_gate --steps 4800 --collocation-points 48 --width 48 --depth 3 --learning-rate 0.003 --seed 7 --plot
```

Check the basis ordering and the literal target before interpreting a score:

```python
from quantum_pinn import make_problem
problem = make_problem("cx")
print(problem.scope)
print(problem.target_gate)
print(problem.h0, problem.control_ops)
print(problem.amplitude_bounds)
```

Shared controls act on the computational and Fourier probe bases. Independent
channel validation uses `d=4` for the average gate fidelity. A gate locally
equivalent to CX need not implement the literal target matrix; local corrections
must be included or explicitly fixed when that is the task.

Before increasing the network size, verify that the available drift and control
directions can generate the desired operation within the duration and bounds.
Missing directions or conserved symmetries can impose a fidelity ceiling that
additional training cannot remove. A failed finite-budget run, by itself, does
not prove such a ceiling or a quantum speed limit.

Keep unsuccessful seeds. Report independent fidelities alongside time, optimizer
steps, network size, and collocation count. Benchmark comparisons need matched
physical tasks and honest computational budgets. This pedagogical model contains
no measured hardware transfer function, multilevel-device calibration, or claim
of experimentally demonstrated CX control.

As a reference for this exact configuration, the independently propagated
average fidelity was 0.974667 on one RTX 5090 run. At 1,500 steps with the same
settings it was 0.767534. The change shows why the optimization budget belongs
with each reported score. These values describe one seed and machine.

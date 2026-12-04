# Lambda transfer with dephasing

The Lambda example introduces two control channels and open-system dynamics.
The model includes dephasing through its collapse operators, so the controls must
steer a density operator rather than a closed-system state vector.

In the basis `|0>, |1>, |2>`, the target is `|0> -> |1>` and

$$
\displaystyle{H(t)=0.2|2\rangle\langle2|+
\frac{u_p(t)|2\rangle\langle0|+u_s(t)|2\rangle\langle1|+\mathrm{h.c.}}{2}.}
$$

The normalized duration is `T=4`, and each drive has amplitude bound `6`.
Spontaneous-emission jumps are `sqrt(0.02)|0><2|` and `sqrt(0.02)|1><2|`.
The additional ground-state projector jumps are `sqrt(0.002)|0><0|` and
`sqrt(0.002)|1><1|`.

```sh
python -m examples.lambda_transfer --steps 1500 --collocation-points 48 --width 48 --depth 3 --learning-rate 0.003 --seed 7 --plot
```

The default uses a resonant bright-state reference. It initializes equal pump
and Stokes drives, each with pulse area `π√2`, and gives the density head the
analytic resonant reference trajectory plus a learned correction. The PINN
residual and the independent solver use the specified detuning and all four
jumps. With seed 7 on an RTX 5090, final target population was 0.986985. The
reference waveform alone gave 0.970111 when propagated with those same detuned
and dissipative dynamics. Try `--control-initialization random` to see how a
search can instead get stuck near the zero-drive solution.

Inspect the actual basis, operators, and rates represented by the model:

```python
from quantum_pinn import make_problem
problem = make_problem("lambda")
print(problem.h0)
print(problem.control_ops)
print(problem.collapse_ops)
print(problem.initial_states, problem.target_states)
```

The Lindblad convention is

$$
\displaystyle{\dot\rho=-i[H,\rho]+\sum_\ell
\left(C_\ell\rho C_\ell^\dagger-
\tfrac12\{C_\ell^\dagger C_\ell,\rho\}\right).}
$$

When a model stores `C = sqrt(gamma)*L`, the coefficient `gamma` already enters
the dissipator through `C`. Do not multiply it into the solver a second time.
Different choices of `L` can give different coherence-decay conventions for the
same symbol `gamma`.

Read the independent validation in `outputs/lambda/report.json`, including all
returned diagnostics. Population transfer to one target is not average gate
fidelity. A high transfer score also does not imply that intermediate populations
or phase relations implement a particular adiabatic protocol.

For a controlled study, change one physical parameter at a time and preserve the
same initializations and training budget. Training at one dephasing strength and
testing the frozen pulse at another strength is a sensitivity study; training
again at each strength answers a different question. This illustrative Markovian
model does not include arbitrary environmental memory or device-specific noise.

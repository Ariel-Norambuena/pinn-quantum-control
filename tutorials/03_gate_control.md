# Hadamard: learn a gate rather than one state

A pulse can transfer one basis state correctly and still apply the wrong relative
phase to another input. The Hadamard example therefore trains shared controls on
the computational basis and a Fourier-related mutually unbiased basis.

The default closed-system model is `H=-0.25 Z+(u_x X+u_y Y)/2`, with normalized
duration `T=2` and amplitude bound `4` for each channel.

```sh
python -m examples.hadamard_gate --steps 1200 --seed 7 --plot
```

The target is

$$
\displaystyle{H=\frac{1}{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}.}
$$

The inputs share a single Hamiltonian control waveform. During training the
network predicts their density trajectories, and its terminal loss compares them
with the corresponding target states. Finite probe agreement is a training
criterion. It does not replace propagation of the resulting quantum channel.

`validate_qutip(problem, result.control)` reconstructs and scores that physical
channel independently. Use its explicitly labeled gate metric in `report.json`.
For a trace-preserving channel and a unitary target, the normalized entanglement
fidelity and Haar-averaged gate fidelity obey

$$
\displaystyle{F_{\rm avg}=\frac{dF_{\rm e}+1}{d+1}.}
$$

Here `d=2`. Global target phase leaves this score unchanged, whereas an incorrect
relative phase generally lowers it. The formula requires the stated channel and
normalization conventions; a trace-decreasing logical projection requires its
survival term instead of `1`.

Compare multiple seeds at fixed duration, model, amplitude limits, and network
size. A longer duration changes the feasible control task, so an improvement
after changing duration alone is not evidence for a better optimizer. This
teaching example does not claim superiority over GRAPE, CRAB, Krotov, or an
analytic pulse.

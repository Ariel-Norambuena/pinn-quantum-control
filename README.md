# Quantum PINN Control

Design smooth quantum controls with a physics-informed neural network in PyTorch, then validate the frozen waveform by solving the dynamics independently in QuTiP. Start with a single population transfer and progress to dissipative three-level dynamics, a Hadamard gate and a controlled-X gate.

[Documentation website](https://ariel-norambuena.github.io/pinn-quantum-control/) · [Tutorials](tutorials/README.md) · [Examples and plotting](examples/README.md)

## Start here

```bash
git clone https://github.com/Ariel-Norambuena/pinn-quantum-control.git
cd pinn-quantum-control
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\Activate.ps1` in Windows PowerShell. For NVIDIA acceleration, install the CUDA-enabled PyTorch wheel recommended for your hardware, driver and operating system. Install PyTorch before the package. [PyTorch install selector](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -e ".[plots,test]"
python -c "import torch, qutip; print(torch.__version__, qutip.__version__, torch.cuda.is_available())"
python -m quantum_pinn transfer --device auto
```

`--device auto` selects CUDA when available, otherwise CPU. Use `--device cuda` to require a CUDA device. Training runs in PyTorch on the chosen device. The independent QuTiP validation in these examples runs on the CPU.

## Tutorials

| Start with | Run | What to verify |
| --- | --- | --- |
| Qubit population transfer | `python -m quantum_pinn transfer` | Final target population and endpoint pulse constraints |
| Open Λ-system transfer | `python -m quantum_pinn lambda` | Lindblad propagation with dephasing and two control channels |
| Hadamard | `python -m quantum_pinn hadamard` | One pulse for several inputs and average gate fidelity |
| Controlled-X | `python -m quantum_pinn cx --steps 4800` | A two-qubit entangling target and a shared waveform across inputs |

The CLI prints independent validation metrics and can save them with `--output runs/report.json`. Use `--help` for options. For a quick installation check, run `python -m quantum_pinn transfer --device cpu --steps 2 --collocation-points 8 --width 8 --depth 1 --validation-samples 65`. Two optimization steps test the software path. The tutorial runs use longer training budgets.

### Example runs

The commands in the table above gave the following QuTiP results on one RTX 5090 with PyTorch 2.11.0+cu128, QuTiP 5.3.1, and seed 7. The two transfer rows report final target population. The gate rows report average gate fidelity.

| Example | Adam steps | Independent score |
| --- | ---: | ---: |
| Qubit transfer | 1,500 | 0.979838 |
| Open Λ transfer with a bright-state reference | 1,500 | 0.986985 |
| Hadamard | 1,500 | 0.999999 |
| Controlled-X | 4,800 | 0.974667 |

## Python API

```python
from quantum_pinn import TrainingConfig, make_problem, train, validate_qutip

problem = make_problem("hadamard")
result = train(problem, TrainingConfig(steps=1500, seed=7, device="auto"))
validation = validate_qutip(problem, result.control)
print(validation["metric"], validation["fidelity"])
```

## How it works

The network takes normalized time as input and produces trial density trajectories and a shared control waveform. The control envelope `16 s² (1-s)²` enforces zero amplitude and first derivative at the two endpoints for `s = t/T`. Adam minimizes the dynamical residual and terminal loss with a positivity penalty. The representation enforces trace and Hermiticity, and the penalty encourages positive learned densities. The examples treat control amplitudes as angular frequencies in normalized units with ℏ = 1.

After fitting, only the waveform enters validation. QuTiP propagates a cubic interpolation of the sampled controls at independent tolerances. State-transfer fidelity for a pure target is its final population. Gate average fidelity comes from the independently reconstructed channel, including the phases between logical states. The JSON reports the integration tolerances and the number of waveform samples. Increase the latter to check sensitivity to the interpolation grid.

These are self-contained educational problems inspired by physics-informed quantum control. The example Hamiltonians, hyperparameters and results are specific to this repository. Training a PINN can be sensitive to seeds, loss weights and target duration. Treat open-system and gate examples as models and validate each waveform. Work on experimental data assimilation and neural controls with tensor-network propagation is ongoing.

## References

- A. Norambuena et al., *Physics-Informed Neural Networks for Quantum Control*, Phys. Rev. Lett. **132**, 010801 (2024). [DOI](https://doi.org/10.1103/PhysRevLett.132.010801)
- L. Fabra et al., *High-fidelity quantum gate learning via physics-informed neural networks* (2026). [Preprint](https://arxiv.org/abs/2611.03851)
- M. A. Nielsen, *A simple formula for the average gate fidelity of a quantum dynamical operation*, Phys. Lett. A **303**, 249–252 (2002). [DOI](https://doi.org/10.1016/S0375-9601(02)01272-0)
- [QuTiP time-evolution documentation](https://qutip.readthedocs.io/en/stable/apidoc/solver.html)

This software is available under the [MIT license](LICENSE).

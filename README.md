# Efficient Simulation of Open Quantum Systems on NISQ Devices

Thesis release code for single-qubit thermalization as an open quantum system.

## Reproducing Figures

Run the interactive entry point:

```bash
python main.py
```

The default workflow does not recompute models or backend simulations. It reuses the saved `result.json` artifacts under `results/` and redraws figures from those artifacts.

When prompted, press Enter to accept the default plotting path:

```text
Run deterministic mathematical models? [y/N]:
Run Qiskit/backend simulations? [y/N]:
Print saved timing estimates? [y/N]:
Plot saved results? [Y/n]:
Plot the standard thesis figure set? [Y/n]:
```

## Saved Results Layout

The saved results are split into two main groups:

- `results/classical_runs/`: deterministic model outputs, organized by model name and timestep.
- `results/fakefez_runs/` and `results/ibm_fez_runs/`: backend simulation outputs, organized by simulation name and step count or run id.

The interactive menu can also browse saved artifacts by result clan, data source, experiment name, and run folder.

## Recomputing Results

Recomputing data is intentionally opt-in. Model generation and backend simulation can require additional code adjustments, Qiskit credentials, backend availability, and long runtimes.

Use the prompts in `main.py` only when you explicitly want to regenerate artifacts, for example deterministic models and/or FakeFez simulations.

## Validation

This thesis release is validated through the main entry point and module import/compilation checks.

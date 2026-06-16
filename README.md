# Efficient Simulation of Open Quantum Systems on NISQ Devices

Code used for the Bachelor Thesis project on single-qubit thermalization as an open quantum system.

The entry point is `main.py`. The main switches are defined at the bottom of the file:

```python
if __name__ == "__main__":
    RUN_MODELS = False
    RUN_SIMULATION = False
    PLOT_FROM_FILE = True
    EXECUTION_TIME = False
    HARDWARE_SHOTS = 4096
    TRANSITION_SHOTS = 1000
    TOTAL_TIME = 100.0
```

Typical usage:

```bash
python main.py
```

By default, the script plots the saved results from `results/`. Set `RUN_MODELS` or `RUN_SIMULATION` to `True` to recompute the corresponding data.

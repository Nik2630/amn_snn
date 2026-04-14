# AMN-SNN

Activity-Dependent Modular Neurogenesis in Spiking Neural Networks for class-incremental continual learning.

## Scope (v1)
- Dataset: Split CIFAR-10 (5 tasks x 2 classes)
- Methods: AMN-SNN, naive SNN, parameter-matched ANN baseline
- Core AMN mechanics:
  - Overlapping groups via soft memberships
  - Adaptive per-group growth thresholds
  - Same-group growth with square-root decay

## Conda setup
```bash
conda env create -f environment.yml
conda activate amn_snn
```

## Quick start
```bash
python scripts/run_quickstart.py --config config/default_experiment.yaml
```

## Main workflow (Notebook + scripts)
Use the notebook as the control plane and call scripts for each experiment.

1. Open `notebooks/01_start_implementation.ipynb`.
2. Run the setup cells and the script-runner cells.
3. The notebook will launch `scripts/run_experiment.py` for AMN, naive SNN, and ANN runs.
4. Aggregate outputs with `scripts/aggregate_results.py`.

Direct script examples:

```bash
python scripts/run_experiment.py --config config/default_experiment.yaml --method amn --seed 42 --output outputs/exp_runs/amn_s42.json
python scripts/run_experiment.py --config config/default_experiment.yaml --method naive_snn --seed 42 --output outputs/exp_runs/naive_snn_s42.json
python scripts/run_experiment.py --config config/default_experiment.yaml --method ann --seed 42 --output outputs/exp_runs/ann_s42.json
python scripts/aggregate_results.py --input-dir outputs/exp_runs --output outputs/exp_runs/summary.json
```

## Project layout
- `amn_snn/data`: Dataset and task stream creation
- `amn_snn/models`: SNN model and AMN growth logic
- `amn_snn/training`: Continual training loop
- `amn_snn/evaluation`: Forgetting and transfer metrics
- `notebooks`: Jupyter experiments

## Notes
- Labels remain global (0-9) for class-incremental evaluation.
- Growth is event-driven during training and bounded by capacity limits.

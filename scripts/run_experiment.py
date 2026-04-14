from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np
import torch
import yaml

from amn_snn.data.split_cifar10 import SplitCIFAR10Scenario
from amn_snn.evaluation.metrics import summarize_metrics
from amn_snn.models.ann_baseline import ANNBaseline
from amn_snn.models.amn_snn import AMNSNN
from amn_snn.training.trainer import ContinualTrainer, TrainConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single continual learning experiment.")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment config yaml")
    parser.add_argument(
        "--method",
        type=str,
        choices=["amn", "naive_snn", "ann"],
        required=True,
        help="Training method to run",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override seed from config")
    parser.add_argument("--output", type=str, required=True, help="Path to save JSON results")
    parser.add_argument(
        "--epochs-per-task",
        type=list,
        default=None,
        help="Optional scalar override for training.epochs_per_task",
    )
    parser.add_argument(
        "--task-limit",
        type=int,
        default=None,
        help="Optional limit on number of tasks from task_splits (for notebook smoke runs)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional override for scenario.batch_size",
    )
    return parser.parse_args()


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(config_value: str) -> torch.device:
    if config_value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(config_value)


def build_model(method: str, model_cfg: Dict[str, Any]) -> torch.nn.Module:
    if method in {"amn", "naive_snn"}:
        return AMNSNN(
            input_dim=int(model_cfg["input_dim"]),
            num_classes=int(model_cfg["num_classes"]),
            num_groups=int(model_cfg["num_groups"]),
            base_neurons_per_group=int(model_cfg["base_neurons_per_group"]),
            max_total_neurons=int(model_cfg["max_total_neurons"]),
            time_steps=int(model_cfg["time_steps"]),
            beta=float(model_cfg["beta"]),
            threshold_lambda=float(model_cfg["threshold_lambda"]),
            threshold_momentum=float(model_cfg["threshold_momentum"]),
            growth_patience=int(model_cfg["growth_patience"]),
            base_growth=int(model_cfg["base_growth"]),
            min_growth=int(model_cfg["min_growth"]),
            max_growth=int(model_cfg["max_growth"]),
            overlap_smoothing=float(model_cfg["overlap_smoothing"]),
            stem_hidden_dim=int(model_cfg.get("snn_stem_hidden_dim", 512)),
        )

    hidden_dim = int(model_cfg.get("ann_hidden_dim", 256))
    return ANNBaseline(
        input_dim=int(model_cfg["input_dim"]),
        num_classes=int(model_cfg["num_classes"]),
        hidden_dim=hidden_dim,
    )


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    seed = int(cfg["seed"] if args.seed is None else args.seed)
    set_seed(seed)
    device = resolve_device(cfg["device"])

    scenario_cfg = cfg["scenario"]
    task_splits = scenario_cfg["task_splits"]
    if args.task_limit is not None:
        task_splits = task_splits[: int(args.task_limit)]

    batch_size = int(scenario_cfg["batch_size"])
    if args.batch_size is not None:
        batch_size = int(args.batch_size)

    pair_seed_cfg = scenario_cfg.get("pair_seed", None)
    pair_seed = seed if pair_seed_cfg is None else int(pair_seed_cfg)
    pairs_per_anchor = int(scenario_cfg.get("pairs_per_anchor", 1))

    scenario = SplitCIFAR10Scenario(
        root=str(Path("data").resolve()),
        task_splits=task_splits,
        batch_size=batch_size,
        num_workers=int(scenario_cfg["num_workers"]),
        pair_mode=bool(scenario_cfg.get("pair_mode", True)),
        pair_seed=pair_seed,
        pairs_per_anchor=pairs_per_anchor,
    )

    model_cfg = cfg["model"]
    model = build_model(args.method, model_cfg).to(device)

    # print(model)  # Uncomment for detailed model architecture printout

    train_cfg = cfg["training"]
    raw_epochs = train_cfg["epochs_per_task"]
    epochs: Union[int, List[int]]
    if isinstance(raw_epochs, list):
        if len(raw_epochs) == 0:
            raise ValueError("training.epochs_per_task list must not be empty")
        epochs = [int(x) for x in raw_epochs]
    else:
        epochs = int(raw_epochs)

    # if args.epochs_per_task is not None:
    #     epochs = int(args.epochs_per_task)

    log_cfg = cfg["logging"]
    trainer = ContinualTrainer(
        model=model,
        device=device,
        train_config=TrainConfig(
            epochs_per_task=epochs,
            lr=float(train_cfg["lr"]),
            weight_decay=float(train_cfg["weight_decay"]),
            log_every_steps=int(log_cfg["log_every_steps"]),
            enable_growth=(args.method == "amn"),
            use_binary_objective=bool(train_cfg.get("use_binary_objective", True)),
            tune_binary_threshold=bool(train_cfg.get("tune_binary_threshold", True)),
            pretrain_enabled=bool(train_cfg.get("pretrain_enabled", True)),
            pretrain_epochs=int(train_cfg.get("pretrain_epochs", 1)),
            pretrain_max_batches_per_task=int(train_cfg.get("pretrain_max_batches_per_task", 40)),
            freeze_old_blocks_after_growth=bool(train_cfg.get("freeze_old_blocks_after_growth", True)),
            freeze_stem_during_growth_phase=bool(train_cfg.get("freeze_stem_during_growth_phase", True)),
            growth_plasticity_steps=int(train_cfg.get("growth_plasticity_steps", 200)),
            log_eval_each_epoch=bool(train_cfg.get("log_eval_each_epoch", True)),
            transition_guard_epochs=int(train_cfg.get("transition_guard_epochs", 1)),
            transition_stability_lambda=float(train_cfg.get("transition_stability_lambda", 1e-4)),
        ),
    )

    # Build task stream once so warm-up and continual run use the same task definitions.
    initial_task_loaders = scenario.task_loaders()
    trainer.pretrain_tasks(initial_task_loaders)

    # Record post-warmup performance before main continual task training begins.
    initial_scores = [trainer.evaluate_with_f1(task.test_loader) for task in initial_task_loaders]
    initial_accuracy_per_task = [acc for acc, _ in initial_scores]
    initial_f1_per_task = [f1 for _, f1 in initial_scores]

    metrics = trainer.run(scenario, task_loaders=initial_task_loaders)
    summary = summarize_metrics(metrics)

    result: Dict[str, Any] = {
        "method": args.method,
        "seed": seed,
        "epochs_per_task": epochs,
        "num_tasks": len(task_splits),
        "batch_size": batch_size,
        "initial_accuracy_per_task": initial_accuracy_per_task,
        "initial_f1_per_task": initial_f1_per_task,
        "summary": summary,
        "accuracy_matrix": metrics.accuracy_matrix,
        "f1_matrix": metrics.f1_matrix,
    }
    if hasattr(model, "total_neurons"):
        result["final_total_neurons"] = int(model.total_neurons)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("Run complete")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()

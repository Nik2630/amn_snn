from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader
from tqdm import tqdm

from amn_snn.evaluation.metrics import ContinualMetrics


@dataclass
class TrainConfig:
    epochs_per_task: Union[int, Sequence[int]]
    lr: float
    weight_decay: float
    log_every_steps: int
    enable_growth: bool = True
    log_binary_diagnostics: bool = True
    use_binary_objective: bool = True
    tune_binary_threshold: bool = True
    pretrain_enabled: bool = True
    pretrain_epochs: int = 1
    pretrain_max_batches_per_task: int = 40
    freeze_old_blocks_after_growth: bool = True
    freeze_stem_during_growth_phase: bool = True
    growth_plasticity_steps: int = 200
    log_eval_each_epoch: bool = False
    transition_guard_epochs: int = 1
    transition_stability_lambda: float = 1e-4


class ContinualTrainer:
    def __init__(self, model: nn.Module, device: torch.device, train_config: TrainConfig) -> None:
        self.model = model
        self.device = device
        self.train_config = train_config
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=train_config.lr, 
            # weight_decay=train_config.weight_decay
        )
        self.binary_threshold: float = 0.5
        self.binary_pos_weight: Optional[torch.Tensor] = None
        self._growth_plasticity_steps_left: int = 0
        self._classifier_old_in_features: Optional[int] = None
        self._transition_anchor_state: Optional[Dict[str, torch.Tensor]] = None

    def _refresh_optimizer(self) -> None:
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.train_config.lr,
            # weight_decay=self.train_config.weight_decay,
        )

    def _forward_train(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
        # Support both AMN-style models (with aux outputs) and plain ANN baselines.
        try:
            out = self.model(x, return_aux=True)
            if isinstance(out, tuple) and len(out) == 2:
                return out[0], out[1]
        except TypeError:
            pass
        return self.model(x), None

    def _binary_pos_logit(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.dim() != 2:
            raise ValueError("Expected 2D logits tensor for binary objective")
        if logits.shape[1] == 1:
            return logits[:, 0]
        if logits.shape[1] == 2:
            # Margin-style binary score from two-class logits.
            return logits[:, 1] - logits[:, 0]
        raise ValueError("Binary objective only supports 1-logit or 2-logit model outputs")

    def _is_binary_batch(self, logits: torch.Tensor, y: torch.Tensor) -> bool:
        if y.numel() == 0:
            return False
        y_min = int(y.min().item())
        y_max = int(y.max().item())
        return y_min >= 0 and y_max <= 1 and logits.dim() == 2 and logits.shape[1] in (1, 2)

    def _estimate_binary_pos_weight(self, loader, max_batches: int = 60) -> Optional[torch.Tensor]:
        pos = 0.0
        total = 0.0
        for batch_idx, (_, y) in enumerate(loader):
            y_cpu = y.detach().cpu()
            if y_cpu.numel() == 0:
                continue
            if int(y_cpu.min().item()) < 0 or int(y_cpu.max().item()) > 1:
                return None
            pos += float((y_cpu == 1).sum().item())
            total += float(y_cpu.numel())
            if batch_idx + 1 >= max_batches:
                break

        if total <= 0:
            return None
        neg = total - pos
        # Guard against zero-division on tiny or degenerate batches.
        pos = max(pos, 1.0)
        neg = max(neg, 1.0)
        ratio = neg / pos
        return torch.tensor(ratio, device=self.device, dtype=torch.float32)

    def _compute_loss(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.train_config.use_binary_objective and self._is_binary_batch(logits, y):
            pos_logit = self._binary_pos_logit(logits)
            y_float = y.float()
            return nn.functional.binary_cross_entropy_with_logits(
                pos_logit,
                y_float,
                pos_weight=self.binary_pos_weight,
            )
        return self.criterion(logits, y)

    def _set_module_requires_grad(self, module: nn.Module, value: bool) -> None:
        for p in module.parameters():
            p.requires_grad = value

    def _activate_growth_plasticity_phase(self, old_classifier_in_features: int) -> None:
        if not hasattr(self.model, "blocks") or not hasattr(self.model, "classifier"):
            return

        blocks = getattr(self.model, "blocks")
        if len(blocks) == 0:
            return

        newest_idx = len(blocks) - 1
        if self.train_config.freeze_old_blocks_after_growth:
            for idx, block in enumerate(blocks):
                self._set_module_requires_grad(block, idx == newest_idx)

        if self.train_config.freeze_stem_during_growth_phase and hasattr(self.model, "stem_fc"):
            self._set_module_requires_grad(getattr(self.model, "stem_fc"), False)
        if self.train_config.freeze_stem_during_growth_phase and hasattr(self.model, "stem_lif"):
            self._set_module_requires_grad(getattr(self.model, "stem_lif"), False)

        self._set_module_requires_grad(getattr(self.model, "classifier"), True)
        self._classifier_old_in_features = int(old_classifier_in_features)
        self._growth_plasticity_steps_left = int(max(0, self.train_config.growth_plasticity_steps))

    def _deactivate_growth_plasticity_phase(self) -> None:
        if not hasattr(self.model, "modules"):
            return
        for m in self.model.modules():
            for p in m.parameters(recurse=False):
                p.requires_grad = True
        self._growth_plasticity_steps_left = 0
        self._classifier_old_in_features = None

    def _apply_classifier_grad_mask(self) -> None:
        if self._classifier_old_in_features is None:
            return
        if not hasattr(self.model, "classifier"):
            return

        classifier = getattr(self.model, "classifier")
        if not isinstance(classifier, nn.Linear):
            return
        if classifier.weight.grad is None:
            return

        old_in = int(self._classifier_old_in_features)
        old_in = max(0, min(old_in, classifier.weight.grad.shape[1]))
        classifier.weight.grad[:, :old_in] = 0.0

    def _move_input_to_device(self, x: Any) -> Any:
        if isinstance(x, (tuple, list)):
            return tuple(item.to(self.device) for item in x)
        return x.to(self.device)

    def _capture_transition_anchor_state(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in self.model.state_dict().items() if torch.is_tensor(v)}

    def _overlap_l2(self, tensor: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if tensor.shape == ref.shape:
            return torch.mean((tensor - ref.to(tensor.device)) ** 2)

        min_shape = tuple(min(a, b) for a, b in zip(tensor.shape, ref.shape))
        if len(min_shape) == 1:
            a = tensor[: min_shape[0]]
            b = ref.to(tensor.device)[: min_shape[0]]
        elif len(min_shape) == 2:
            a = tensor[: min_shape[0], : min_shape[1]]
            b = ref.to(tensor.device)[: min_shape[0], : min_shape[1]]
        else:
            return torch.tensor(0.0, device=tensor.device)
        return torch.mean((a - b) ** 2)

    def _transition_stability_penalty(self) -> torch.Tensor:
        if self._transition_anchor_state is None:
            return torch.tensor(0.0, device=self.device)

        penalty = torch.tensor(0.0, device=self.device)
        count = 0
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            ref = self._transition_anchor_state.get(name)
            if ref is None:
                continue
            penalty = penalty + self._overlap_l2(p, ref)
            count += 1

        if count == 0:
            return torch.tensor(0.0, device=self.device)
        return penalty / float(count)

    def _compute_f1(self, preds: torch.Tensor, targets: torch.Tensor, num_classes: int) -> float:
        if preds.numel() == 0:
            return 0.0

        if num_classes == 2:
            # Macro-F1 for binary tasks to penalize one-class collapse more fairly.
            f1_vals = []
            for cls in (0, 1):
                tp = ((preds == cls) & (targets == cls)).sum().item()
                fp = ((preds == cls) & (targets != cls)).sum().item()
                fn = ((preds != cls) & (targets == cls)).sum().item()
                denom = (2 * tp + fp + fn)
                f1_vals.append((2 * tp / denom) if denom > 0 else 0.0)
            return sum(f1_vals) / len(f1_vals)

        # Macro-F1 fallback for multiclass.
        f1_vals = []
        for cls in range(num_classes):
            tp = ((preds == cls) & (targets == cls)).sum().item()
            fp = ((preds == cls) & (targets != cls)).sum().item()
            fn = ((preds != cls) & (targets == cls)).sum().item()
            denom = (2 * tp + fp + fn)
            f1_vals.append((2 * tp / denom) if denom > 0 else 0.0)
        return sum(f1_vals) / len(f1_vals)

    def _binary_confusion_stats(self, preds: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        tp = float(((preds == 1) & (targets == 1)).sum().item())
        fp = float(((preds == 1) & (targets == 0)).sum().item())
        tn = float(((preds == 0) & (targets == 0)).sum().item())
        fn = float(((preds == 0) & (targets == 1)).sum().item())
        total = float(preds.numel())
        pred_pos_rate = float((preds == 1).float().mean().item()) if total > 0 else 0.0
        return {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "pred_pos_rate": pred_pos_rate,
        }

    def _estimate_positive_ratio(self, loader, max_batches: int = 20) -> Optional[float]:
        labels: List[torch.Tensor] = []
        for batch_idx, (_, y) in enumerate(loader):
            labels.append(y.detach().cpu())
            if batch_idx + 1 >= max_batches:
                break
        if not labels:
            return None
        y_all = torch.cat(labels)
        if y_all.numel() == 0:
            return None
        if int(y_all.min().item()) < 0 or int(y_all.max().item()) > 1:
            return None
        return float((y_all == 1).float().mean().item())

    def _epochs_for_task(self, task_id: int) -> int:
        epochs_cfg = self.train_config.epochs_per_task
        if isinstance(epochs_cfg, int):
            return max(1, int(epochs_cfg))
        if len(epochs_cfg) == 0:
            raise ValueError("epochs_per_task sequence must not be empty")
        if task_id < len(epochs_cfg):
            return max(1, int(epochs_cfg[task_id]))
        # If fewer values are provided than tasks, reuse the last value.
        return max(1, int(epochs_cfg[-1]))

    def train_task(
        self,
        task_id: int,
        loader,
        epoch_end_callback: Optional[Callable[[int], None]] = None,
    ) -> None:
        self.binary_pos_weight = self._estimate_binary_pos_weight(loader)
        task_epochs = self._epochs_for_task(task_id)
        for epoch in range(task_epochs):
            self.model.train()
            pbar = tqdm(loader, desc=f"task={task_id} epoch={epoch+1}", leave=False)
            for step, (x, y) in enumerate(pbar, start=1):
                x, y = self._move_input_to_device(x), y.to(self.device)

                self.optimizer.zero_grad(set_to_none=True)
                logits, aux = self._forward_train(x)
                loss = self._compute_loss(logits, y)

                if (
                    task_id > 0
                    and epoch < int(max(0, self.train_config.transition_guard_epochs))
                    and self.train_config.transition_stability_lambda > 0.0
                    and self._transition_anchor_state is not None
                ):
                    stability_penalty = self._transition_stability_penalty()
                    loss = loss + float(self.train_config.transition_stability_lambda) * stability_penalty

                loss.backward()
                self._apply_classifier_grad_mask()
                self.optimizer.step()

                if self._growth_plasticity_steps_left > 0:
                    self._growth_plasticity_steps_left -= 1
                    if self._growth_plasticity_steps_left == 0:
                        self._deactivate_growth_plasticity_phase()

                if (
                    self.train_config.enable_growth
                    and aux is not None
                    and "group_activity" in aux
                    and hasattr(self.model, "maybe_grow")
                ):
                    old_classifier_in = int(getattr(self.model, "classifier").in_features)
                    growth_stats = self.model.maybe_grow(aux["group_activity"].detach())
                    if growth_stats.get("grew", 0.0) > 0:
                        self._activate_growth_plasticity_phase(old_classifier_in_features=old_classifier_in)
                        self._refresh_optimizer()

                if step % self.train_config.log_every_steps == 0:
                    postfix = {"loss": f"{loss.item():.4f}"}
                    if hasattr(self.model, "total_neurons"):
                        postfix["neurons"] = getattr(self.model, "total_neurons")
                    if self.binary_pos_weight is not None:
                        postfix["pos_w"] = f"{float(self.binary_pos_weight.item()):.2f}"
                    if task_id > 0 and epoch < int(max(0, self.train_config.transition_guard_epochs)):
                        postfix["guard"] = f"lam={self.train_config.transition_stability_lambda:.1e}"
                    if self._growth_plasticity_steps_left > 0:
                        postfix["freeze_steps"] = self._growth_plasticity_steps_left
                    pbar.set_postfix(**postfix)

            if epoch_end_callback is not None:
                epoch_end_callback(epoch + 1)

        if self._growth_plasticity_steps_left > 0:
            self._deactivate_growth_plasticity_phase()

    def pretrain_tasks(self, task_loaders: Sequence[Any]) -> None:
        if not self.train_config.pretrain_enabled or self.train_config.pretrain_epochs <= 0:
            return
        if len(task_loaders) == 0:
            return

        first_loader = task_loaders[0].train_loader
        mixed_dataset = ConcatDataset([task.train_loader.dataset for task in task_loaders])
        mixed_loader = DataLoader(
            mixed_dataset,
            batch_size=first_loader.batch_size,
            shuffle=True,
            num_workers=first_loader.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

        max_total_batches = self.train_config.pretrain_max_batches_per_task * len(task_loaders)

        print(
            "[pretrain] "
            f"enabled epochs={self.train_config.pretrain_epochs} "
            f"max_batches_per_task={self.train_config.pretrain_max_batches_per_task} "
            f"mode=mixed total_batches_per_epoch={max_total_batches}"
        )
        self.binary_pos_weight = self._estimate_binary_pos_weight(mixed_loader)
        self.model.train()
        for epoch in range(self.train_config.pretrain_epochs):
            pbar = tqdm(
                mixed_loader,
                desc=f"pretrain mixed epoch={epoch + 1}",
                leave=False,
            )
            for step, (x, y) in enumerate(pbar, start=1):
                if step > max_total_batches:
                    break

                x, y = self._move_input_to_device(x), y.to(self.device)
                self.optimizer.zero_grad(set_to_none=True)
                logits, aux = self._forward_train(x)
                loss = self._compute_loss(logits, y)
                loss.backward()
                self.optimizer.step()

                if step % self.train_config.log_every_steps == 0:
                    postfix = {"loss": f"{loss.item():.4f}"}
                    if hasattr(self.model, "total_neurons"):
                        postfix["neurons"] = getattr(self.model, "total_neurons")
                    if self.binary_pos_weight is not None:
                        postfix["pos_w"] = f"{float(self.binary_pos_weight.item()):.2f}"
                    pbar.set_postfix(**postfix)

    @torch.no_grad()
    def _tune_binary_threshold(self, loader, max_batches: int = 60) -> Optional[float]:
        self.model.eval()
        probs: List[torch.Tensor] = []
        tgts: List[torch.Tensor] = []
        for batch_idx, (x, y) in enumerate(loader):
            x = self._move_input_to_device(x)
            y = y.to(self.device)
            logits = self.model(x)
            if not self._is_binary_batch(logits, y):
                return None
            pos_logit = self._binary_pos_logit(logits)
            probs.append(torch.sigmoid(pos_logit).detach().cpu())
            tgts.append(y.detach().cpu())
            if batch_idx + 1 >= max_batches:
                break

        if not probs:
            return None

        p = torch.cat(probs)
        t = torch.cat(tgts)
        target_pos_rate = float((t == 1).float().mean().item())
        # Candidate thresholds from score distribution + a fixed grid for stability.
        quantiles = np.linspace(0.15, 0.85, 15)
        q_thr = np.quantile(p.numpy(), quantiles)
        grid_thr = np.linspace(0.30, 0.70, 21)
        thresholds = np.unique(np.clip(np.concatenate([q_thr, grid_thr]), 1e-4, 1.0 - 1e-4))

        best_thr = self.binary_threshold
        best_score = -1e9
        best_dist = float("inf")
        for thr in thresholds:
            pred = (p >= float(thr)).long()
            pred_pos = float((pred == 1).float().mean().item())
            # Reject degenerate thresholds that collapse predictions to one class.
            if pred_pos < 0.05 or pred_pos > 0.95:
                continue
            f1 = self._compute_f1(pred, t, num_classes=2)
            # Prefer thresholds that keep predicted positive rate close to observed data ratio.
            score = f1 - 0.25 * abs(pred_pos - target_pos_rate)
            dist = abs(float(thr) - 0.5)
            if score > best_score or (abs(score - best_score) < 1e-8 and dist < best_dist):
                best_score = score
                best_thr = float(thr)
                best_dist = dist

        if best_score < -1e8:
            # Quantile fallback preserves class balance better than fixed 0.5.
            return float(np.quantile(p.numpy(), 1.0 - target_pos_rate))
        return best_thr

    @torch.no_grad()
    def evaluate(self, loader) -> float:
        acc, _ = self.evaluate_with_f1(loader)
        return acc

    @torch.no_grad()
    def evaluate_with_f1(self, loader) -> Tuple[float, float]:
        stats = self.evaluate_detailed(loader)
        return float(stats["accuracy"]), float(stats["f1"])

    @torch.no_grad()
    def evaluate_detailed(self, loader) -> Dict[str, float]:
        self.model.eval()
        total = 0
        correct = 0
        all_preds: List[torch.Tensor] = []
        all_targets: List[torch.Tensor] = []
        num_classes = None
        for x, y in loader:
            x, y = self._move_input_to_device(x), y.to(self.device)
            logits = self.model(x)
            if num_classes is None:
                num_classes = int(logits.shape[1])

            if self._is_binary_batch(logits, y):
                pos_logit = self._binary_pos_logit(logits)
                pred = (torch.sigmoid(pos_logit) >= self.binary_threshold).long()
            else:
                pred = torch.argmax(logits, dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
            all_preds.append(pred.detach().cpu())
            all_targets.append(y.detach().cpu())

        accuracy = (correct / total) if total > 0 else 0.0
        if total == 0 or num_classes is None:
            return {"accuracy": accuracy, "f1": 0.0}

        preds_cat = torch.cat(all_preds)
        targets_cat = torch.cat(all_targets)
        f1 = self._compute_f1(preds_cat, targets_cat, num_classes=num_classes)
        result: Dict[str, float] = {"accuracy": accuracy, "f1": f1}
        if num_classes == 2:
            result.update(self._binary_confusion_stats(preds_cat, targets_cat))
        return result

    def run(self, scenario, task_loaders: Optional[Sequence[Any]] = None) -> ContinualMetrics:
        if task_loaders is None:
            task_loaders = scenario.task_loaders()
        acc_matrix: List[List[float]] = []
        f1_matrix: List[List[float]] = []
        self._transition_anchor_state = None

        for task_id, task in enumerate(task_loaders):
            if self.train_config.log_binary_diagnostics:
                train_pos = self._estimate_positive_ratio(task.train_loader)
                test_pos = self._estimate_positive_ratio(task.test_loader)
                if train_pos is not None and test_pos is not None:
                    print(
                        f"[data] task={task_id + 1} pos_ratio(train~{train_pos:.3f}, test~{test_pos:.3f})"
                    )

            def _epoch_end_eval(epoch_idx: int) -> None:
                if not self.train_config.log_eval_each_epoch:
                    return
                for eval_task_id in range(len(task_loaders)):
                    eval_loader = task_loaders[eval_task_id].test_loader
                    eval_stats = self.evaluate_detailed(eval_loader)
                    if self.train_config.log_binary_diagnostics and "tp" in eval_stats:
                        print(
                            "[eval] "
                            f"after_train_task={task_id + 1} "
                            f"epoch={epoch_idx} "
                            f"eval_task={eval_task_id + 1} "
                            f"acc={eval_stats['accuracy']:.3f} "
                            f"f1={eval_stats['f1']:.3f} "
                            f"pred_pos={eval_stats['pred_pos_rate']:.3f} "
                            f"tp={int(eval_stats['tp'])} fp={int(eval_stats['fp'])} "
                            f"tn={int(eval_stats['tn'])} fn={int(eval_stats['fn'])}"
                        )

            self.train_task(task_id, task.train_loader, epoch_end_callback=_epoch_end_eval)
            if self.train_config.tune_binary_threshold:
                tuned = self._tune_binary_threshold(task.train_loader)
                if tuned is not None:
                    self.binary_threshold = tuned
                    if self.train_config.log_binary_diagnostics:
                        print(f"[threshold] after_task={task_id + 1} binary_threshold={self.binary_threshold:.3f}")

            row = []
            row_f1 = []
            # Evaluate all tasks at every step so trajectory plots are complete.
            for eval_task_id in range(len(task_loaders)):
                eval_loader = task_loaders[eval_task_id].test_loader
                eval_stats = self.evaluate_detailed(eval_loader)
                row.append(float(eval_stats["accuracy"]))
                row_f1.append(float(eval_stats["f1"]))

                if self.train_config.log_binary_diagnostics and "tp" in eval_stats:
                    print(
                        "[eval] "
                        f"after_train_task={task_id + 1} "
                        f"eval_task={eval_task_id + 1} "
                        f"acc={eval_stats['accuracy']:.3f} "
                        f"f1={eval_stats['f1']:.3f} "
                        f"pred_pos={eval_stats['pred_pos_rate']:.3f} " # predicted positive rate is a useful sanity check for binary tasks
                        f"tp={int(eval_stats['tp'])} fp={int(eval_stats['fp'])} " # true/false positive counts can help diagnose class collapse failure modes
                        f"tn={int(eval_stats['tn'])} fn={int(eval_stats['fn'])}"
                    )
            acc_matrix.append(row)
            f1_matrix.append(row_f1)

            # Anchor current model state for the next task transition guard.
            self._transition_anchor_state = self._capture_transition_anchor_state()

        return ContinualMetrics(accuracy_matrix=acc_matrix, f1_matrix=f1_matrix)

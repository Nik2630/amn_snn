from __future__ import annotations

from typing import Dict, List, Tuple

import snntorch as snn
import torch
from torch import Tensor, nn


class SpikeBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, beta: float) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        self.lif = snn.Leaky(beta=beta)

    def forward(self, x_t: Tensor, mem: Tensor) -> Tuple[Tensor, Tensor]:
        cur = self.fc(x_t)
        spk, mem = self.lif(cur, mem)
        return spk, mem


class AMNSNN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        num_groups: int,
        base_neurons_per_group: int,
        max_total_neurons: int,
        time_steps: int,
        beta: float,
        threshold_lambda: float,
        threshold_momentum: float,
        growth_patience: int,
        base_growth: int,
        min_growth: int,
        max_growth: int,
        overlap_smoothing: float,
        stem_hidden_dim: int = 512,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        # Kept for config compatibility; AMN now does not predefine groups.
        self.num_groups = num_groups
        self.max_total_neurons = max_total_neurons
        self.time_steps = time_steps
        self.base_growth = base_growth
        self.min_growth = min_growth
        self.max_growth = max_growth
        self.threshold_lambda = threshold_lambda
        self.threshold_momentum = threshold_momentum
        self.growth_patience = growth_patience
        self.overlap_smoothing = overlap_smoothing
        self.stem_hidden_dim = int(max(1, stem_hidden_dim))

        # Reference-inspired SNN stem: linear -> LIF dynamics before adaptive growth block.
        self.stem_fc = nn.Linear(self.input_dim, self.stem_hidden_dim)
        self.stem_lif = snn.Leaky(beta=beta)

        initial_neurons = max(1, int(base_neurons_per_group))
        self.blocks = nn.ModuleList([SpikeBlock(self.stem_hidden_dim, initial_neurons, beta=beta)])

        self.classifier = nn.Linear(self.total_neurons, num_classes)

        # Counter per neuron: incremented when it is highly activated at a growth event.
        self.register_buffer("neuron_counters", torch.zeros(self.total_neurons, dtype=torch.long))
        # Scalar growth trigger persistence counter.
        self.register_buffer("trigger_counter", torch.zeros(1, dtype=torch.long))
        self.register_buffer("beta_buffer", torch.tensor(float(beta), dtype=torch.float32))

    @property
    def total_neurons(self) -> int:
        return sum(block.fc.out_features for block in self.blocks)

    def _sample_spikes(self, x: Tensor) -> Tensor:
        x = x.view(x.size(0), -1)
        x = torch.clamp(x, 0.0, 1.0)
        seq = torch.bernoulli(x.unsqueeze(0).repeat(self.time_steps, 1, 1))
        return seq

    def _encode_image(self, x: Tensor) -> Tuple[Tensor, List[Tensor], Tensor]:
        spike_seq = self._sample_spikes(x)
        stem_mem = torch.zeros(x.size(0), self.stem_hidden_dim, device=x.device)
        mem_states = [torch.zeros(x.size(0), b.fc.out_features, device=x.device) for b in self.blocks]
        feature_acc = []
        block_spike_acc = [torch.zeros(x.size(0), b.fc.out_features, device=x.device) for b in self.blocks]

        for t in range(self.time_steps):
            x_t = spike_seq[t]
            stem_cur = self.stem_fc(x_t)
            stem_spk, stem_mem = self.stem_lif(stem_cur, stem_mem)
            step_features = []
            for i, block in enumerate(self.blocks):
                spk, mem = block(stem_spk, mem_states[i])
                mem_states[i] = mem
                block_spike_acc[i] += spk
                step_features.append(spk)
            feature_acc.append(torch.cat(step_features, dim=1))

        features = torch.stack(feature_acc, dim=0).mean(dim=0)
        mean_spikes_per_block = [b.mean(dim=0) / self.time_steps for b in block_spike_acc]
        neuron_activity = torch.cat(mean_spikes_per_block, dim=0)
        return features, mean_spikes_per_block, neuron_activity

    def forward(self, x: Tensor | tuple[Tensor, Tensor], return_aux: bool = False):
        if isinstance(x, (tuple, list)) and len(x) == 2:
            xa, xb = x
        elif x.dim() == 5 and x.size(1) == 2:
            xa, xb = x[:, 0], x[:, 1]
        else:
            # Backward compatibility: single-image input falls back to identical-pair comparison.
            xa, xb = x, x

        fa, block_activity_a, group_activity_a = self._encode_image(xa)
        fb, block_activity_b, group_activity_b = self._encode_image(xb)

        pair_features = (fa - fb).abs()
        logits = self.classifier(pair_features)

        if not return_aux:
            return logits

        group_activity = 0.5 * (group_activity_a + group_activity_b)
        mean_spikes_per_block = [0.5 * (a + b) for a, b in zip(block_activity_a, block_activity_b)]

        return logits, {
            "group_activity": group_activity.detach(),
            "block_activity": mean_spikes_per_block,
        }

    def _grow_size(self, growth_count: int) -> int:
        # User rule: always grow one neuron. Decay is implemented via patience growth.
        size = 1
        remaining = self.max_total_neurons - self.total_neurons
        return max(0, min(size, remaining))

    def _expand_classifier(self, new_neurons: int) -> None:
        old_layer = self.classifier
        new_layer = nn.Linear(old_layer.in_features + new_neurons, old_layer.out_features).to(old_layer.weight.device)
        with torch.no_grad():
            new_layer.weight[:, : old_layer.in_features].copy_(old_layer.weight)
            new_layer.bias.copy_(old_layer.bias)
            nn.init.xavier_uniform_(new_layer.weight[:, old_layer.in_features :])
        self.classifier = new_layer

    def _flat_to_block_index(self, flat_idx: int) -> Tuple[int, int]:
        running = 0
        for b_idx, block in enumerate(self.blocks):
            width = block.fc.out_features
            if flat_idx < running + width:
                return b_idx, flat_idx - running
            running += width
        raise IndexError("Neuron index out of range")

    def maybe_grow(self, group_activity: Tensor) -> Dict[str, float]:
        # Here group_activity is treated as neuron-wise activation vector.
        neuron_activity = group_activity.view(-1)
        if neuron_activity.numel() != self.total_neurons:
            return {"grew": 0.0}

        mean_val = neuron_activity.mean()
        std_val = neuron_activity.std(unbiased=False)
        threshold = mean_val + self.threshold_lambda * std_val
        high_mask = neuron_activity > threshold

        if not bool(high_mask.any()):
            self.trigger_counter.zero_()
            return {"grew": 0.0}

        self.trigger_counter += 1

        high_indices = torch.nonzero(high_mask, as_tuple=False).view(-1)
        counters_on_device = self.neuron_counters.to(neuron_activity.device)
        high_counters = counters_on_device[high_indices]
        mode_counter = int(torch.mode(high_counters).values.item()) if high_counters.numel() > 0 else 0

        # Decay redefined: patience increases with mode(counter of highly active neurons).
        dynamic_patience = int(self.growth_patience + mode_counter)
        if int(self.trigger_counter.item()) < dynamic_patience:
            return {
                "grew": 0.0,
                "dynamic_patience": float(dynamic_patience),
                "mode_counter": float(mode_counter),
            }

        delta = self._grow_size(mode_counter)
        if delta <= 0:
            return {"grew": 0.0}

        device = next(self.parameters()).device
        new_block = SpikeBlock(self.stem_hidden_dim, delta, beta=float(self.beta_buffer.item())).to(device)

        # Initialize from the currently most active neuron to preserve feature continuity.
        best_flat_idx = int(high_indices[torch.argmax(neuron_activity[high_indices])].item())
        parent_block_idx, parent_neuron_idx = self._flat_to_block_index(best_flat_idx)
        with torch.no_grad():
            parent_w = self.blocks[parent_block_idx].fc.weight[parent_neuron_idx : parent_neuron_idx + 1]
            parent_b = self.blocks[parent_block_idx].fc.bias[parent_neuron_idx : parent_neuron_idx + 1]
            new_block.fc.weight.copy_(parent_w + 0.01 * torch.randn_like(parent_w))
            new_block.fc.bias.copy_(parent_b + 0.01 * torch.randn_like(parent_b))

        self.blocks.append(new_block)
        self._expand_classifier(delta)

        # Update counters: high-activation neurons gain +1; new neuron starts at 0.
        counters_cpu = self.neuron_counters.detach().cpu().clone()
        counters_cpu[high_indices.detach().cpu()] += 1
        counters_cpu = torch.cat([counters_cpu, torch.zeros(1, dtype=counters_cpu.dtype)], dim=0)
        self.neuron_counters = counters_cpu.to(self.neuron_counters.device)

        self.trigger_counter.zero_()

        return {
            "grew": 1.0,
            "delta": float(delta),
            "high_neurons": float(high_indices.numel()),
            "dynamic_patience": float(dynamic_patience),
            "mode_counter": float(mode_counter),
        }

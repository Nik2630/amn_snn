
from amn_snn.models.amn_snn import AMNSNN


def test_square_root_growth_decreases():
    model = AMNSNN(
        input_dim=3072,
        num_classes=10,
        num_groups=2,
        base_neurons_per_group=4,
        max_total_neurons=128,
        time_steps=2,
        beta=0.95,
        threshold_lambda=1.0,
        threshold_momentum=0.95,
        growth_patience=2,
        base_growth=16,
        min_growth=2,
        max_growth=32,
        overlap_smoothing=0.1,
    )
    assert model._grow_size(0) >= model._grow_size(3)

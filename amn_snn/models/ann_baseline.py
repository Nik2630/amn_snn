from __future__ import annotations

from torch import Tensor, nn


class ANNBaseline(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def _encode_image(self, x: Tensor) -> Tensor:
        x = x.view(x.size(0), -1)
        return self.encoder(x)

    def forward(self, x: Tensor | tuple[Tensor, Tensor]) -> Tensor:
        if isinstance(x, (tuple, list)) and len(x) == 2:
            xa, xb = x
        elif x.dim() == 5 and x.size(1) == 2:
            xa, xb = x[:, 0], x[:, 1]
        else:
            # Backward compatibility: single-image input falls back to identical-pair comparison.
            xa, xb = x, x

        fa = self._encode_image(xa)
        fb = self._encode_image(xb)
        pair_feat = (fa - fb).abs()
        return self.head(pair_feat)

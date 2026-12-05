
import torch
import torch.nn as nn

class DigitPatternNet(nn.Module):
    """
    Single hidden layer pattern recognition neural network for 1024-d digit bitmaps
    """
    def __init__(self, input_dim: int = 1024, hidden_dim: int = 100, num_classes: int = 10, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU()
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
    
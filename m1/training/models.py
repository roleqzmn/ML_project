from torch import nn
from torchaudio.transforms import MelSpectrogram

from normalize_audio import SR

ACTIVATIONS = {"relu": nn.ReLU, "leaky_relu": nn.LeakyReLU, "sigmoid": nn.Sigmoid}
INITIALIZATIONS = ("default", "xavier", "he")


class LogMelCNN(nn.Module):
    """Map each audio clip to one logit for the allowed class."""

    def __init__(self):
        super().__init__()
        self.mel = MelSpectrogram(sample_rate=SR, n_fft=400, hop_length=160,
                                  n_mels=64, f_min=40, f_max=7600)

    def forward(self, audio):
        spec = self.mel(audio).clamp_min(1e-6).log()
        mean = spec.mean(dim=(-2, -1), keepdim=True)
        std = spec.std(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
        return self.network(((spec - mean) / std).unsqueeze(1)).squeeze(1)


class BaselineCNN(LogMelCNN):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 1)), nn.Flatten(),
            nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1),
        )


class ResidualBlock(nn.Module):
    def __init__(self, branch):
        super().__init__()
        self.branch = branch

    def forward(self, x):
        out = self.branch(x)
        # Match channel counts without adding trainable weights.
        skip = nn.functional.pad(x, (0, 0, 0, 0, 0, out.size(1) - x.size(1)))
        return out + skip


def _build_network(channels, convolutions_per_block, batch_norm, dropout, activation, init, *, residual=False):
    if activation not in ACTIVATIONS or init not in INITIALIZATIONS:
        raise ValueError(f"Unknown activation or initialization: {activation}, {init}")
    activation_layer = ACTIVATIONS[activation]
    if batch_norm not in ("none", "before", "after") or not 0 <= dropout < 1:
        raise ValueError("Expected batch_norm in {none, before, after} and 0 <= dropout < 1")

    layers = []
    inputs = 1
    for outputs in channels:
        block = []
        for i in range(convolutions_per_block):
            block.append(nn.Conv2d(inputs, outputs, 3, padding=1))
            if batch_norm == "before":
                block.append(nn.BatchNorm2d(outputs))
            if residual and i == convolutions_per_block - 1:
                block = [ResidualBlock(nn.Sequential(*block))]
            block.append(activation_layer())
            if batch_norm == "after":
                block.append(nn.BatchNorm2d(outputs))
            inputs = outputs
        layers.extend(block)
        layers.append(nn.MaxPool2d(2))

    layers.extend([nn.AdaptiveAvgPool2d((4, 1)), nn.Flatten(), nn.Linear(4 * channels[-1], 64), activation_layer()])
    if dropout:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(64, 1))
    network = nn.Sequential(*layers)
    if init != "default":
        # Keep the logit layer and all biases identical across initialization trials.
        for layer in network.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)) and layer is not network[-1]:
                if init == "xavier":
                    nn.init.xavier_uniform_(layer.weight)
                else:
                    nn.init.kaiming_uniform_(layer.weight, mode="fan_in", nonlinearity="relu")
    return network


class ImprovedCNN(LogMelCNN):
    def __init__(self, batch_norm="before", dropout=0.3, activation="relu", init="default"):
        super().__init__()
        self.network = _build_network((16, 32, 64), 1, batch_norm, dropout, activation, init)


class DeepCNN(LogMelCNN):
    # Output channels per block and convolutions before each pooling step.
    VARIANTS = {
        "standard": ((16, 32, 64, 128), 1),
        "double": ((16, 32, 64), 2),
        "wide": ((32, 64, 128), 1),
    }

    def __init__(self, variant="standard", batch_norm="before", dropout=0.3, activation="relu", init="default"):
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(f"Unknown DeepCNN variant: {variant}")
        channels, repeats = self.VARIANTS[variant]
        self.network = _build_network(channels, repeats, batch_norm, dropout, activation, init)


class ResidualCNN(LogMelCNN):
    def __init__(self, batch_norm="before", dropout=0.3, activation="relu", init="default"):
        super().__init__()
        channels, repeats = DeepCNN.VARIANTS["double"]
        self.network = _build_network(channels, repeats, batch_norm, dropout, activation, init, residual=True)


MODEL_CLASSES = {
    "baseline": BaselineCNN,
    "improved": ImprovedCNN,
    "deep": DeepCNN,
    "residual": ResidualCNN,
}


def create_model(name, **options):
    if name not in MODEL_CLASSES:
        raise ValueError(f"Unknown model: {name}")
    return MODEL_CLASSES[name](**options)

"""Neural networks: a CNN character classifier and a CRNN (CNN + BiLSTM + CTC)
sequence recogniser for words / sentences."""

from __future__ import annotations

import torch
import torch.nn as nn


def _conv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class CharCNN(nn.Module):
    """VGG-style CNN for 28x28 characters (MNIST: ~99.6%, EMNIST-balanced: ~90%)."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            _conv(1, 32), _conv(32, 32), nn.MaxPool2d(2), nn.Dropout(0.1),    # 14x14
            _conv(32, 64), _conv(64, 64), nn.MaxPool2d(2), nn.Dropout(0.15),  # 7x7
            _conv(64, 128), nn.MaxPool2d(2), nn.Dropout(0.2),                 # 3x3
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 3 * 3, 256, bias=False), nn.BatchNorm1d(256),
            nn.ReLU(inplace=True), nn.Dropout(0.4), nn.Linear(256, num_classes))

    def forward(self, x):  # x: (B, 1, 28, 28)
        return self.classifier(self.features(x))


class CRNN(nn.Module):
    """Convolutional Recurrent Neural Network (Shi et al., 2015).

    Input (B, 1, 32, W) -> CNN feature map (B, C, 1, W/4) -> sequence of W/4
    column features -> 2-layer BiLSTM -> per-frame class scores, trained with
    CTC loss so no character-level alignment is needed.
    """

    def __init__(self, num_chars: int, hidden: int = 128, width: int = 160, mid: int = 96):
        super().__init__()
        c, m = width, mid
        self.cnn = nn.Sequential(
            _conv(1, 32), nn.MaxPool2d(2, 2),                          # 16 x W/2
            _conv(32, 64), nn.MaxPool2d(2, 2),                         # 8  x W/4
            _conv(64, m), _conv(m, m), nn.MaxPool2d((2, 1)),           # 4  x W/4
            _conv(m, c), _conv(c, c), nn.MaxPool2d((2, 1)),            # 2  x W/4
            nn.Conv2d(c, c, (2, 1), bias=False), nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),                                     # 1  x W/4
            nn.Dropout2d(0.1),
        )
        self.rnn = nn.LSTM(c, hidden, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=0.25)
        self.fc = nn.Linear(hidden * 2, num_chars + 1)  # +1 for CTC blank (0)

    @staticmethod
    def output_length(width: int | torch.Tensor):
        return width // 4

    def forward(self, x):
        f = self.cnn(x).squeeze(2).permute(0, 2, 1)  # (B, T, C)
        f, _ = self.rnn(f)
        return self.fc(f)  # (B, T, num_chars + 1) logits


def ctc_greedy_decode(logits: torch.Tensor, alphabet: str, lengths=None):
    """Best-path CTC decoding -> list of (text, confidence)."""
    probs = logits.softmax(-1)
    conf, idx = probs.max(-1)
    results = []
    for b in range(idx.shape[0]):
        T = int(lengths[b]) if lengths is not None else idx.shape[1]
        seq, prev, cs = [], 0, []
        for t in range(T):
            k = int(idx[b, t])
            if k != 0 and k != prev:
                seq.append(alphabet[k - 1])
                cs.append(float(conf[b, t]))
            prev = k
        text = "".join(seq)
        text = " ".join(text.split())  # collapse duplicated / edge spaces
        results.append((text, float(sum(cs) / len(cs)) if cs else 0.0))
    return results


def save_checkpoint(path, model, meta: dict):
    torch.save({"state_dict": model.state_dict(), **meta}, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt["arch"] == "charcnn":
        model = CharCNN(len(ckpt["classes"]))
    elif ckpt["arch"] == "crnn":
        model = CRNN(len(ckpt["alphabet"]), hidden=ckpt["hidden"], width=ckpt["width"],
                     mid=ckpt["mid"])
    else:
        raise ValueError(f"Unknown architecture {ckpt['arch']}")
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt

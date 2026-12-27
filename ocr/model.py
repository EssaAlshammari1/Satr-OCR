"""The CNN. Nothing pretrained: every weight starts random and is learned here.

Input:  1 x 64 x W picture of a text line (ink = 1, paper = 0)
Output: for each 4-pixel slice, a score per character plus a "blank" (CTC).
"""
import torch
from torch import nn


class Block(nn.Module):
    """Two 3x3 convolutions with a shortcut around them."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out))
        self.skip = nn.Identity() if c_in == c_out else nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        return torch.relu(self.body(x) + self.skip(x))


class Context(nn.Module):
    """Looks sideways along the line so each slice knows its neighbours."""

    def __init__(self, c, dilation):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(c, c, 5, padding=2 * dilation, dilation=dilation, groups=c, bias=False), nn.BatchNorm1d(c),
            nn.Conv1d(c, c, 1, bias=False), nn.BatchNorm1d(c), nn.ReLU(inplace=True), nn.Dropout(0.1),
            nn.Conv1d(c, c, 1, bias=False), nn.BatchNorm1d(c))

    def forward(self, x):
        return torch.relu(x + self.body(x))


FIRST = {"height": 48, "widths": [24, 48, 112, 224], "blocks": [1, 2, 2], "channels": 320, "context": [1, 2, 3]}
SHAPE = {"height": 64, "widths": [24, 56, 128, 256], "blocks": [1, 2, 3], "channels": 384, "context": [1, 2, 4, 1, 2, 4]}


class LineCNN(nn.Module):
    def __init__(self, n_chars, shape=SHAPE):
        super().__init__()
        self.shape = shape
        c0, c1, c2, c3 = shape["widths"]
        n1, n2, n3 = shape["blocks"]
        channels = shape["channels"]

        def stage(c_in, c_out, n):
            return [Block(c_in if i == 0 else c_out, c_out) for i in range(n)]

        self.features = nn.Sequential(
            nn.Conv2d(1, c0, 3, padding=1, bias=False), nn.BatchNorm2d(c0), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                # half height, half width
            *stage(c0, c1, n1), nn.MaxPool2d(2),            # quarter height, quarter width
            *stage(c1, c2, n2), nn.MaxPool2d((2, 1)),       # from here only the height shrinks
            *stage(c2, c3, n3), nn.MaxPool2d((2, 1)),
            nn.Conv2d(c3, channels, (shape["height"] // 16, 1), bias=False), nn.BatchNorm2d(channels), nn.ReLU(inplace=True))
        self.context = nn.Sequential(*[Context(channels, d) for d in shape["context"]], nn.Dropout(0.15))
        self.head = nn.Conv1d(channels, n_chars + 1, 1)  # class 0 is the CTC blank

    def forward(self, x):
        return self.head(self.context(self.features(x).squeeze(2)))  # batch x classes x time


def save_model(path, model, chars, info):
    tmp = path.with_suffix(".tmp")
    torch.save({"chars": chars, "info": info, "shape": model.shape,
                "weights": {k: v.detach().cpu().half() if v.is_floating_point() else v.cpu()
                            for k, v in model.state_dict().items()}}, tmp)
    tmp.replace(path)


def load_model(path, device="cpu"):
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = LineCNN(len(data["chars"]), data.get("shape", FIRST))
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in data["weights"].items()})
    return model.to(device).eval(), data["chars"], data["info"]


def decode(logits, chars):
    """Best path CTC decoding -> list of (visual-order text, confidence of each character)."""
    probs, best = logits.float().softmax(1).max(1)
    out = []
    for p, b in zip(probs.cpu().tolist(), best.cpu().tolist()):
        text, conf, last = [], [], 0
        for pi, bi in zip(p, b):
            if bi != 0:
                if bi != last:
                    text.append(chars[bi - 1]); conf.append(pi)
                else:
                    conf[-1] = max(conf[-1], pi)
            last = bi
        out.append(("".join(text), conf))
    return out

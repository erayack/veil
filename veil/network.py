"""Byte mask experiment. Zero is padding; raw bytes use indices 1..256."""
import torch
from torch import nn

WIDTH = 128
LENGTH = 128
# Same number of channels. Wider receptive field (133 instead of 55 bytes).
DILATIONS = (1, 1, 2, 3, 4, 4, 3, 2, 1, 1)


class Block(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.conv = nn.Conv2d(WIDTH, WIDTH, (1, 7), padding=(0, 3 * dilation),
                              dilation=(1, dilation), bias=False)
        self.bn = nn.BatchNorm2d(WIDTH)

    def forward(self, x):
        return torch.relu(x + self.bn(self.conv(x)))


class Micro(nn.Module):
    def __init__(self, context=False, structured=False):
        super().__init__()
        self.embedding = nn.Embedding(257, WIDTH, padding_idx=0)
        rates = DILATIONS if context or structured else (1,) * 9
        self.structured = structured
        # A single projection fuses the independent mask, start and end heads.
        self.encoder = nn.Sequential(*(Block(d) for d in rates), nn.Conv2d(WIDTH, 3 if structured else 1, 1))

    def forward(self, ids):
        # On MPS (torch 2.7.1), explicitly mask padding gradients and use contiguous NCHW.
        x = self.embedding(ids) * (ids != 0).unsqueeze(-1)
        x = x.transpose(1, 2).unsqueeze(2).contiguous()
        scores = self.encoder(x)[:, :, 0, :]
        return scores if self.structured else scores[:, 0, :]


def encode(cases, length=LENGTH, structured=False):
    ids, targets = [], []
    for case in cases:
        raw = case.text.encode()
        if len(raw) > length:
            raise ValueError("fixture exceeds the model window")
        ids.append([b + 1 for b in raw] + [0] * (length - len(raw)))
        y = [0.] * length
        if structured:
            starts, ends = [0.] * length, [0.] * length
        for start, end in case.spans:
            y[start:end] = [1.] * (end - start)
            if structured:
                starts[start] = ends[end-1] = 1.
        targets.append([y, starts, ends] if structured else y)
    return torch.tensor(ids, dtype=torch.int32), torch.tensor(targets)


def decode_edges(case, scores, edge_cost=1.5):
    """Best non-overlapping spans. Only start/end on whole UTF-8 characters.

    For each prefix, keep the best score with no unfinished span and the best
    score with one open span. Remember the winning start at each closure.
    """
    mask, starts, ends = scores
    closed, opened = 0., -float('inf')
    pos = start = 0
    back = {}
    for char in case.text:
        end = pos + len(char.encode())
        # Clip mask evidence so a long run cannot drown out the edge scores.
        begin = closed + float(starts[pos]) - edge_cost
        if begin > opened:
            opened, start = begin, pos
        opened += .35 * min(4., max(-4., float(max(mask[pos:end]))))
        finish = opened + float(ends[end-1]) - edge_cost
        if finish > closed:
            closed = finish
            back[end] = (start, True)
        else:
            back[end] = (pos, False)
        pos = end
    spans = []
    while pos:
        prev, secret = back[pos]
        if secret:
            spans.append((prev, pos))
        pos = prev
    return spans[::-1]


def decode(case, scores):
    # Cover the full codepoint if any of its UTF-8 bytes were marked.
    spans = []
    pos = 0
    for char in case.text:
        end = pos + len(char.encode())
        if max(scores[pos:end]) >= 0:
            if spans and spans[-1][1] == pos:
                spans[-1] = (spans[-1][0], end)
            else:
                spans.append((pos, end))
        pos = end
    return spans


def load(context=False, structured=False):
    model = Micro(context=context, structured=structured)
    name = 'veil' if structured else 'context' if context else 'micro'
    path = f'.build/{name}.pt'
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval()

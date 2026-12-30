"""Train only on generated training templates; use fixed step count, not test feedback."""
import argparse
import json
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from veil.data.boundary import boundary_stream
from veil.data.corpus import augmented, evaluation
from veil.data.context import WINDOW, training_stream
from veil.evaluation.metrics import report
from veil.network import LENGTH, Micro, encode, decode, decode_edges

STEPS, BATCH = 1500, 64
CONTEXT_STEPS, CONTEXT_BATCH = 2800, 48
STRUCTURED_STEPS = 4400
SEED = 2904


def train(context=False, structured=False):
    rng = random.Random(SEED)
    if structured:
        steps, batch, length = STRUCTURED_STEPS, CONTEXT_BATCH, WINDOW
        name, data = 'veil', boundary_stream(rng)
    elif context:
        steps, batch, length = CONTEXT_STEPS, CONTEXT_BATCH, WINDOW
        name, data = 'context', training_stream(rng)
    else:
        steps, batch, length = STEPS, BATCH, LENGTH
        name, data = 'micro', iter(lambda: augmented(rng), None)
    torch.manual_seed(SEED)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = Micro(context=context, structured=structured).to(device)
    print(device, sum(p.numel() for p in model.parameters()), 'parameters')
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.001, steps, pct_start=0.08)
    weight = torch.tensor([[2.], [12.], [12.]] if structured else 2., device=device)
    start = perf_counter()
    for step in range(1, steps + 1):
        cases = [next(data) for _ in range(batch)]
        ids, y = encode(cases, length, structured=structured)
        ids, y = ids.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        logits = model(ids)
        loss = binary_cross_entropy_with_logits(logits, y, pos_weight=weight, reduction='none')
        if structured:
            loss = loss.sum(dim=1)
        loss = (loss * (ids != 0)).sum() / (ids != 0).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        schedule.step()
        if step == 1 or step % 50 == 0:
            print(step, float(loss.detach()), round(perf_counter() - start, 2), 'seconds')
    model.eval()
    torch.save(model.cpu().state_dict(), f'.build/{name}.pt')
    model.to(device)
    cases = evaluation()
    with torch.inference_mode():
        scores = torch.cat([model(x.to(device)).cpu() for x in encode(cases, length)[0].split(batch)]).tolist()
    decoder = decode_edges if structured else decode
    results = report(cases, [decoder(c, s) for c, s in zip(cases, scores)])
    output = 'torch' if name == 'micro' else f'{name}-torch'
    Path(f'.build/{output}.json').write_text(json.dumps(results, indent=2))
    print(results['overall'])


if __name__ == '__main__':
    Path('.build').mkdir(exist_ok=True)
    parser = argparse.ArgumentParser()
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument('--context', action='store_true')
    variant.add_argument('--structured', action='store_true')
    train(**vars(parser.parse_args()))

"""Local Core ML inference and document-level UTF-8 span decoding."""
from pathlib import Path

import numpy as np

from .data.corpus import Case
from .network import decode, decode_edges

WIDTH = 512
# Context uses +/-66 bytes. Adjacent windows each have a 96-byte margin.
STRIDE = WIDTH - 192


def engine(path):
    import coremltools as ct
    model = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    return lambda x: model.predict({'ids': x})['logits'][0]


def document_logits(case, infer, structured=False):
    raw = case.text.encode()
    ids = np.frombuffer(raw, dtype=np.uint8).astype(np.int32) + 1
    shape = (3,) if structured else ()
    scores = np.empty((*shape, ids.size), dtype=np.float32)
    for start in range(0, ids.size, STRIDE):
        chunk = ids[start:start + WIDTH]
        x = np.zeros((1, WIDTH), dtype=np.int32)
        x[0, :len(chunk)] = chunk
        logits = infer(x)
        if logits.shape != (*shape, WIDTH) or not np.isfinite(logits).all():
            raise ValueError('invalid model output')
        last = start + WIDTH >= ids.size
        left = 0 if start == 0 else (WIDTH - STRIDE) // 2
        right = len(chunk) if last else (WIDTH + STRIDE) // 2
        scores[..., start+left:start+right] = logits[..., left:right]
        if last:
            break
    return scores


def predict(case, infer, structured=False, mask_only=False):
    # Decode once in document coordinates, including multibyte and cross-window spans.
    scores = document_logits(case, infer, structured)
    if structured:
        return decode(case, scores[0]) if mask_only else decode_edges(case, scores)
    return decode(case, scores)


def load_scanner(package=Path(".build/Veil.mlpackage")):
    """Load the 512-byte Core ML model once. Reuse the scanner across documents."""
    infer = engine(package)

    def scan(text):
        """Return non-overlapping (start, end) UTF-8 byte offsets, end exclusive."""
        return predict(Case("", text, ()), infer, structured=True)

    return scan

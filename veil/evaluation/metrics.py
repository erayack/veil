"""Do not count partial masks as successful protection."""
from collections import Counter


def score(cases, predictions):
    totals = Counter(covered=0, overmasked=0, partial=0, missed=0)
    for case, spans in zip(cases, predictions, strict=True):
        expected, found = set(case.spans), set(spans)
        size = len(case.text.encode())
        if not all(0 <= a < b <= size for a, b in found):
            raise ValueError("invalid predicted byte interval")
        totals['actual'] += len(expected)
        totals['predicted'] += len(found)
        totals['exact'] += len(found & expected)
        for x, y in expected:
            covered = any(a <= x and y <= b for a, b in found)
            overlap = any(a < y and b > x for a, b in found)
            totals['covered'] += covered
            totals['overmasked'] += covered and (x, y) not in found
            totals['partial'] += overlap and not covered
            totals['missed'] += not overlap
        totals['clean'] += not expected
        totals['false_alerts'] += bool(found) and not expected
    n, m = totals['actual'], totals['predicted']
    return dict(totals, exact_f1=round(2 * totals['exact'] / max(1, n + m), 4),
                coverage=round(totals['covered'] / max(1, n), 4))


def report(cases, predictions):
    from veil.data.corpus import fingerprint
    results = dict(fixture=fingerprint(cases), overall=score(cases, predictions))
    for group in sorted({c.group for c in cases}):
        rows = [(c, p) for c, p in zip(cases, predictions) if c.group == group]
        results[group] = score(*zip(*rows))
    return results

"""Training inputs for the wider-context CNN. Never read a test file here."""
import json
from pathlib import Path
import string

from veil.data.corpus import Case, DECOYS, FIELDS, augmented

WINDOW = 192
SOURCES = ('templates', 'configs', 'http', 'negatives')


def read_aparte(path):
    """ODC-BY: apartejs/aparte-secrets-data and apartejs/aparte-secrets-gold."""
    with Path(path).open(encoding='utf-8') as stream:
        for i, line in enumerate(stream, 1):
            row = json.loads(line)
            text = row['text']
            spans = []
            for s in row['secrets']:
                a, b = s['start'], s['end']
                if not 0 <= a < b <= len(text) or text[a:b] != s['text']:
                    raise ValueError(f'Invalid annotation in {path} line {i}')
                spans.append((len(text[:a].encode()), len(text[:b].encode())))
            yield Case(row['lang'], text, tuple(sorted(spans)))


def crop(rng, case, length=WINDOW):
    raw = case.text.encode()
    if len(raw) <= length:
        return case
    # Mix uniform windows and windows centered on a uniformly selected positive.
    if case.spans and rng.random() < 0.75:
        a, b = rng.choice(case.spans)
        start = rng.randint(min(a, b - length), max(a, b - length))
        start = max(0, min(len(raw) - length, start))
    else:
        start = rng.randrange(len(raw) - length + 1)
    end = start + length
    while raw[start] & 0xC0 == 0x80:
        start += 1
    while end < len(raw) and raw[end] & 0xC0 == 0x80:
        end -= 1
    spans = tuple((max(0, a-start), min(end, b)-start) for a, b in case.spans if a < end and b > start)
    return Case(case.group, raw[start:end].decode(), spans)


# Cross the same value distributions with a sensitive or public role.
PRIVATE = FIELDS + ['secret_key', 'password', 'passcode', 'passphrase', 'auth_token',
                    'client_secret', 'Bearer', 'X-API-Key', 'parola', 'şifrem', 'anahtarım']
PUBLIC = ['branch', 'build', 'uuid', 'checksum', 'hash', 'revision', 'requestId',
          'public_id', 'ref', 'user', 'trace', 'session_id', 'digest', 'filename', 'version']
PIECES = ['Kahve', 'Ankara', 'Sky', 'Dragon', 'Stone', 'Pear', 'Tree', 'İzmir', 'red', 'green',
          'Rabbit', 'Beacon', 'kedi', 'Armut', 'Nehir', 'Tatil', 'Gece', 'Bilgi', 'Time', 'Dünya']


def fragment(rng):
    sensitive = rng.random() < .55
    cue = rng.choice(PRIVATE if sensitive else PUBLIC)
    if rng.random() < .3:
        cue = cue.upper()
    if sensitive and rng.random() < .2:
        sensitive = False
        value = rng.choice(DECOYS + ['REPLACE_ME', 'example', 'your-token-here', 'undefined'])
    elif rng.random() < .4:
        value = rng.choice(PIECES) + str(rng.randint(10, 9999)) + rng.choice('!$#-_') + rng.choice(PIECES)
    else:
        alphabet = rng.choice([string.ascii_letters + string.digits + '_-!$#', '0123456789abcdef'])
        value = ''.join(rng.choices(alphabet, k=rng.randint(8, 48)))
    quote = rng.choice(['"', "'", '', '', '`', '\\"'])
    prefix = rng.choice(['  ', 'resp: ', '$ ', 'server ', 'INFO: ', '+', 'curl --', 'staging ', ''])
    left, right = rng.choice([
        (cue + rng.choice([' ', ': ', '=', ' = ', ' is ', ' → ']), ''),
        ('"' + cue + '": ', '}'), ('  ' + cue + '\n  data: ', '\n'),
        ('my ' + cue + ' is ', ' please review.'), ('bu ' + cue + ': ', ' ile tekrar dene.'),
        ('--' + cue + ' ', ' --debug'), (cue + ' is now ', '.'),
    ])
    return prefix + left + quote, value, quote + right, sensitive


def compose(rng):
    raw = bytearray()
    spans = []
    for _ in range(rng.randint(1, 4)):
        if raw:
            raw.extend(rng.choice([b'\n', b', ', b' | ', b'\r\n', b'\\n']))
        left, value, right, sensitive = fragment(rng)
        raw.extend(left.encode())
        start = len(raw)
        raw.extend(value.encode())
        if sensitive:
            spans.append((start, len(raw)))
        raw.extend(right.encode())
    return Case('mixed', raw.decode(), tuple(spans))


def training_stream(rng):
    pools = [list(read_aparte(f'.build/train/{name}.jsonl')) for name in SOURCES]
    while True:
        p = rng.random()
        if p < .55:
            pool = rng.choices(pools, weights=[70, 14, 9, 7])[0]
            case = rng.choice(pool)
        elif p < .72:
            case = augmented(rng)
        else:
            case = compose(rng)
        yield crop(rng, case)

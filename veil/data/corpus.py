"""Synthetic fixtures only. Labels are half-open UTF-8 byte intervals."""
import hashlib
import json
import random
import string
from dataclasses import asdict, dataclass

# Split by template, not by random rows. @ marks the value slot.
TRAIN = {
    "config": ['@KEY@="@";', "@KEY@='@'", 'export @KEY@=@', '  @KEY@: "@"',
               '"@KEY@": "@"', 'const @KEY@ = "@";', '@KEY@ = @', '+ @KEY@: @'],
    "auth": ['Authorization: Bearer @', 'https://app:@%host.invalid',
             'curl -u admin:@ /', 'auth --password @ --verbose', 'login(user, "@")'],
    "en": ['my password is @', 'use @ as the password', 'token: @ please check',
           'the API key is "@"', "our password = '@'", 'sign in with password @'],
    "tr": ['şifrem @', 'parolam: @', 'API anahtarım "@"', 'şifre olarak @ kullan',
           'giriş şifresi: @', 'test parolası @'],
    "log": ['INFO user=bob password=@ retry=2', 'header X-API-Key: @', 'session_token=@; path=/',
            'stdout: access_token=@', 'POST /?api_key=@&format=json'],
    "clean": ['build_sha=@', 'request_id: @', 'const branch = "@";', 'version=@',
              'my branch is @', 'public id: @', 'password reset for @', 'şifreyi @ için sıfırla',
              'checksum: @', 'filename = "@"', 'passwordField.name = "@"'],
}
TEST = {
    "config": ['[db]\n  @KEY@ = "@" # rotate', '{"config":{"@KEY@":"@"}}',
               '  - name: @KEY@\n    value: "@"', '+export @KEY@=\'@\''],
    "auth": ['curl -H "Authorization: Bearer @" https://service.invalid',
             'postgresql://dev:@%localhost:5432/app', 'client.login("dev", "@")'],
    "en": ['Please try the staging password @ for me.', 'I changed my password to "@" today.',
           'Here is my access token: `@`'],
    "tr": ['Veritabanı şifrem @ bunu kontrol eder misin?', 'Yeni parolayı "@" yaptım.',
           '🔑 Servis anahtarı: @'],
    "log": ['[WARN] request headers: {"X-API-Key":"@"}', 'cmd: deploy --token=@ --quiet',
            'result={"stdout":"password=\\"@\\""}'],
    "clean": ['commit @', 'git checkout -b @', 'X-Request-ID: @', 'şifre sıfırlama isteği: @',
              'cache.digest = "@"', '{"trace_id":"@"}', 'Can you reset the password for @?'],
}
FIELDS = ['DB_PASSWORD', 'api_key', 'password', 'token', 'secret', 'access_token', 'API_KEY']
DECOYS = ['${DB_PASSWORD}', 'null', 'getPassword()', '<REDACTED>', '********', 'process.env.TOKEN']
WORDS = ['Tulip', 'Cedar', 'Lemon', 'Orchid', 'Çınar', 'Deniz', 'Güneş']


@dataclass(frozen=True)
class Case:
    group: str
    text: str
    spans: tuple


def example(rng, templates):
    group = rng.choice(list(templates))
    pattern = rng.choice(templates[group]).replace('@KEY@', rng.choice(FIELDS))
    left, right = pattern.split('@')
    right = right.replace('%', '@')
    left = rng.choice(['', '', '  ', '👋 ', 'debug: ', 'build OK\n']) + left
    positive = group != 'clean' and rng.random() < 0.75
    if group != 'clean' and not positive:
        value = rng.choice(DECOYS)
    elif rng.random() < 0.45:
        value = rng.choice(WORDS) + str(rng.randrange(100, 99999)) + rng.choice('!$#-') + rng.choice(WORDS)
    else:
        alphabet = rng.choice([string.ascii_letters + string.digits + '_-!', '0123456789abcdef'])
        value = ''.join(rng.choices(alphabet, k=rng.randint(10, 36)))
    start = len(left.encode())
    spans = ((start, start + len(value.encode())),) if positive else ()
    return Case(group, left + value + right, spans)


# Additional training-only variety. Arbitrary fields and prose should not be
# masked just because they contain an opaque identifier. Vary both sides.
def augmented(rng):
    if rng.random() < 0.6:
        return example(rng, TRAIN)
    key = ''.join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 10)))
    labels = ['name', 'target', 'short', 'build', 'mail', 'output', 'home', 'data', 'file', 'repo', 'keyframe']
    cue = rng.choice(labels) + rng.choice(['.', '_', '-', ' ']) + key
    filler = ' '.join(rng.choice(labels) for _ in range(rng.randint(1, 4)))
    delim = rng.choice([' ', '=', ': ', ' => ', ' = ', '":', ' --'])
    quote = rng.choice(['', '"', "'", '`', '\\"'])
    pattern = filler + ' ' + cue + delim + quote + '@' + quote + rng.choice(['', '}', ' ok', ';', ' |'])
    if rng.random() < 0.55:
        return example(rng, {'clean': [pattern]})
    cue2 = rng.choice(FIELDS + ['passphrase', 'auth', 'secret_key', 'şifre', 'parola', 'access token'])
    return example(rng, {'mixed': [pattern.replace(cue, cue2)]})


def evaluation():
    rng = random.Random(1701)
    cases = []
    seen = set()
    while len(cases) < 600:
        case = example(rng, TEST)
        if case.text not in seen:
            cases.append(case)
            seen.add(case.text)
    return cases


def fingerprint(cases):
    data = json.dumps([asdict(c) for c in cases], sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()

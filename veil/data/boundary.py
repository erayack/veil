"""Generated multilingual examples and byte-exact JSON augmentation for Veil."""
import json
import string

from veil.data.context import PIECES, SOURCES, compose, crop, read_aparte
from veil.data.corpus import Case, DECOYS, augmented

# Every template can contain a synthetic value or a reference/placeholder.
MESSAGES = {
    'en': (['The temporary passphrase for the build machine is {}.',
            'My access token: {}. Can you check this?', 'Set the password to {} and retry.',
            'For staging I use {} as the login password.', 'The password was changed to {} yesterday.'],
           ['I forgot the password. Can I recover it?', 'The login prompt keeps appearing.',
            'This password field is empty.', 'Could you check the terminal output below?']),
    'tr': (['Deneme hesabının parolası {} olarak ayarlandı.', 'Benim şifrem {}. Tekrar deneyelim.',
            'API anahtarını {} ile değiştirdim.', 'Oturum belirtecim: {}', 'Giriş yaparken {} şifresini kullan.',
            'Kablosuz ağın şifresi {} olacak.', 'Yeni erişim anahtarımız {}.'],
           ['Şifremi unuttum, nasıl sıfırlarım?', 'Erişim anahtarını nereden alabilirim?',
            'Parola değişikliği için bir bağlantı gerekiyor.', 'Çıktıyı kontrol eder misin?']),
    'fr': (['Voici le mot de passe provisoire : {}.', 'Ma clé API est {} pour le test.',
            'Pour le compte local, utilise {} comme mot de passe.', 'Mon jeton vaut {}.'],
           ['Comment réinitialiser mon mot de passe ?', 'La clé est introuvable.',
            'Je ne peux plus ouvrir ma session.']),
    'es': (['Mi contraseña del servidor es {}.', 'La clave de acceso es {}.',
            'Usa {} como contraseña de prueba.'],
           ['No me acuerdo de la contraseña.', '¿Dónde encuentro la clave?']),
    'de': (['Das Passwort für mein Konto lautet {}.', 'Mein API-Schlüssel ist {}.',
            'Verwende {} als neues Kennwort.'],
           ['Ich habe das Passwort vergessen.', 'Wie kann ich den Schlüssel ersetzen?']),
}


def message(rng):
    lang = rng.choices(list(MESSAGES), [3, 4, 2, 1, 1])[0]
    templates, clean = MESSAGES[lang]
    if rng.random() < .18:
        return Case(lang, rng.choice(clean), ())
    quote = rng.choice(['', '', '"', "'", '`', '**'])
    left, right = rng.choice(templates).split('{}')
    left += quote
    decoy = rng.random() < .12
    if decoy:
        value = rng.choice(DECOYS)
    elif rng.random() < .5:
        value = (rng.choice(PIECES) + rng.choice('-_!/#') + rng.choice(PIECES)
                 + str(rng.randint(10, 9999)) + rng.choice(['', '!', '#', '$']))
    else:
        alphabet = string.ascii_letters + string.digits + '_-!#$%@+/='
        value = ''.join(rng.choices(alphabet, k=rng.randint(9, 42)))
    start = len(left.encode())
    spans = () if decoy else ((start, start + len(value.encode())),)
    return Case(lang, left + value + quote + right, spans)


def wrap(case, prefix, suffix):
    offset = len(prefix.encode())
    return Case(case.group, prefix + case.text + suffix,
                tuple((a+offset, b+offset) for a, b in case.spans))


def serialize(case, key, ascii_only):
    """JSON-escape each section separately: identical values can have different labels."""
    def escape(raw):
        return json.dumps(raw.decode(), ensure_ascii=ascii_only)[1:-1].encode()

    raw = case.text.encode()
    out = bytearray(('{' + json.dumps(key) + ':"').encode())
    spans = []
    pos = 0
    for a, b in case.spans:
        out.extend(escape(raw[pos:a]))
        start = len(out)
        out.extend(escape(raw[a:b]))
        spans.append((start, len(out)))
        pos = b
    out.extend(escape(raw[pos:]))
    out.extend(b'"}')
    return Case(case.group, out.decode(), tuple(spans))


def boundary_stream(rng):
    pools = [list(read_aparte(f'.build/train/{name}.jsonl')) for name in SOURCES]
    while True:
        p = rng.random()
        if p < .55:
            case = rng.choice(rng.choices(pools, weights=[74, 12, 8, 6])[0])
        elif p < .77:
            case = message(rng)
        elif p < .9:
            case = compose(rng)
        else:
            case = augmented(rng)
        # Expose both edges to surrounding prose, not only start/end padding.
        if rng.random() < .6:
            clean = MESSAGES.get(case.group, MESSAGES['en'])[1]
            case = wrap(case, rng.choice(clean) + rng.choice([' ', '\n', '\n\n']),
                        rng.choice([' ', '\n']) + rng.choice(clean))
        if rng.random() < .4:
            case = serialize(case, rng.choice(['content', 'stdout', 'message', 'text', 'body']),
                             ascii_only=rng.random() < .2)
            if rng.random() < .1:
                case = serialize(case, 'payload', False)
        yield crop(rng, case)

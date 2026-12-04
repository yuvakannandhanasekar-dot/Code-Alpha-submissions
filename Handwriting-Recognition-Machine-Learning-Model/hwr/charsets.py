"""Label <-> character maps for every dataset / split the project supports."""

import string

DIGITS = string.digits
UPPER = string.ascii_uppercase
LOWER = string.ascii_lowercase

# EMNIST "balanced" merges lowercase letters that look like their uppercase
# form (c, i, j, k, l, m, o, p, s, u, v, w, x, y, z) -> 47 classes.
EMNIST_BALANCED = list(DIGITS + UPPER + "abdefghnqrt")

CHARSETS = {
    "mnist": list(DIGITS),
    "emnist-digits": list(DIGITS),
    "emnist-mnist": list(DIGITS),
    "emnist-balanced": EMNIST_BALANCED,
    "emnist-bymerge": EMNIST_BALANCED,
    "emnist-byclass": list(DIGITS + UPPER + LOWER),
    # 'letters' labels are 1..26 (case-insensitive); we shift them to 0..25.
    "emnist-letters": list(UPPER),
}

# Alphabet the CRNN emits (CTC blank is index 0, so char i -> label i + 1).
CRNN_ALPHABET = DIGITS + UPPER + LOWER + " "

# Lowercase letter shapes, used to render realistic synthetic text lines.
ASCENDERS = set("bdfhklt")
DESCENDERS = set("gjpqy")

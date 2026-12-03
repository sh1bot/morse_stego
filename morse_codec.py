"""
morse_codec -- the pure morse codec shared by encode and decode, plus a
standalone tool to decode cover text back to the hidden string.

No torch or transformers here: this is the import-light half that both the
generator (morse_stego.py, which imports these functions) and anyone who just
wants to read a cover string can use. The single symbol mapping (wordtomorse)
lives here so the text that drives generation and the parser that reads it back
can never drift apart.

    cover text  --cover_to_morse-->  morse  --morse_to_text-->  hidden string

The cover carries the message only in the words *after* the generation prompt --
those seed words map to symbols too, so pass the prompt to strip it first.

Symbol definition (changed 2026-12-03, see wordtomorse): a word's symbol is
the class of its terminal letter -- its last alphabetic character, with all
punctuation disregarded -- and a word with no letters at all is filler,
carrying no symbol and skipped on decode.

As a tool:

    python3 morse_codec.py "a place where they ... more."
    python3 morse_codec.py "The weather today is a place ... more." --prompt "The weather today is"
    echo "<cover text>" | python3 morse_codec.py
"""

import argparse
import re
import sys

ENDERS = {".", "?", "!"}

# International Morse: letters + digits.
MORSE = {
    "A": ".-",    "B": "-...",  "C": "-.-.",  "D": "-..",   "E": ".",
    "F": "..-.",  "G": "--.",   "H": "....",  "I": "..",    "J": ".---",
    "K": "-.-",   "L": ".-..",  "M": "--",    "N": "-.",    "O": "---",
    "P": ".--.",  "Q": "--.-",  "R": ".-.",   "S": "...",   "T": "-",
    "U": "..-",   "V": "...-",  "W": ".--",   "X": "-..-",  "Y": "-.--",
    "Z": "--..",
    "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-",
    "5": ".....", "6": "-....", "7": "--...", "8": "---..", "9": "----.",
}
MORSE_INV = {code: letter for letter, code in MORSE.items()}


def wordtomorse(word):
    """Map a whole word to its morse symbol: '.', '-', ' ', or None.

    The symbol is decided by the word's TERMINAL LETTER: its last alphabetic
    character, disregarding any other punctuation ("foo," -> 'o'). Changed
    2026-12-03: previously the raw last character decided, so a
    punctuation-final word fell through to gap -- that is what made the
    "word + comma" fusion a gap carrier. That trick is retired: punctuation
    is decoration, it never carries a symbol itself, and a comma may be
    attached to any carrier without changing its symbol ("outside," is a
    gap word, terminal letter 'e').

    The letter -> class sets are a frequency-matched re-spread (adopted
    2026-12-03, replacing the original vowel/consonant classes): the class
    shares of natural word endings (Brown corpus, token-weighted) roughly
    match the symbol demand of typical English plaintext (~dot 39% /
    dash 25% / gap 36%), so no class is starved or flooded.

    Dot   = terminal letter in {d, n, o, t, y}      (~39% of word endings)
    Space = terminal letter in {e, g, s}            (~36%)
    Dash  = terminal letter in the remaining 18 letters,
            {a, b, c, f, h, i, j, k, l, m, p, q, r, u, v, w, x, z}  (~25%)
    None  = the word contains no letters at all: it yields no symbol and is
            FILLER -- legitimate cover text that carries nothing, skipped
            by cover_to_morse and never counted in the offset.

    The whole word is passed in (not just its terminal letter) and this is
    the single place both encode and decode decide a symbol, so a future
    rule can weigh more of the word without the two sides drifting apart."""
    last = None
    for c in reversed(word):
        if c.isalpha():
            last = c.lower()
            break
    if last is None:
        return None
    if last in "dnoty":
        return "."
    if last in "egs":
        return " "
    return "-"


def normalize(text):
    """Uppercase and keep only morse-encodable characters, collapsing whitespace
    to single word breaks. This is exactly what a decoded round trip can
    reproduce (morse is case-insensitive and has only the table's characters)."""
    words = []
    for word in text.upper().split():
        kept = "".join(c for c in word if c in MORSE)
        if kept:
            words.append(kept)
    return " ".join(words)


def text_to_morse(text, word_sep="   "):
    """Encode text to a morse string (letters space-separated, words by word_sep).

    The default word_sep is three spaces so the result is only dots, dashes and
    spaces -- reproducible one-token-per-symbol by a constraint that has no way
    to emit a '/'. morse_to_text decodes ' / ' and 3+ spaces alike."""
    words = []
    for word in text.upper().split():
        words.append(" ".join(MORSE.get(ch, "?") for ch in word))
    return word_sep.join(words)


def morse_to_text(morse):
    """Decode a morse string to text. Words split on ' / ' or 3+ spaces; letters
    within a word split on single spaces. Unknown codes -> '?'."""
    words = []
    for word in re.split(r"\s*/\s*|\s{3,}", morse.strip()):
        if not word:
            continue
        words.append("".join(MORSE_INV.get(code, "?") for code in word.split()))
    return " ".join(words)


def message_words(cover):
    """Split cover text into the words that carry the message: whitespace-
    separated, with the trailing sentence-ender (the postcondition slot, not part
    of the message) stripped first."""
    cover = cover.rstrip()
    while cover and cover[-1] in ENDERS:
        cover = cover[:-1].rstrip()
    return cover.split()


def cover_to_morse(cover):
    """Reverse cover text back to its morse string by reading whole words.

    Each whitespace word maps to one morse symbol via wordtomorse, except
    words with no letters at all, which are filler (wordtomorse -> None)
    and are skipped: they carry no symbol and do not shift the alignment of
    the words around them. A word may be any number of LM tokens -- reading
    words instead of tokens is what lets encode and decode meet over the
    plain string, with no token boundaries to preserve."""
    return "".join(sym for w in message_words(cover)
                   if (sym := wordtomorse(w)) is not None)


def strip_prompt(cover, prompt):
    """Drop a known seed prompt from the front of the cover, if present, so only
    the message-bearing words remain."""
    prompt = prompt.strip()
    if prompt and cover.strip().startswith(prompt):
        return cover.strip()[len(prompt):]
    return cover


def decode_cover(cover, prompt=""):
    """Cover text -> hidden string, in one call (strip the prompt, then
    cover_to_morse, then morse_to_text)."""
    return morse_to_text(cover_to_morse(strip_prompt(cover, prompt)))


def main(argv=None):
    """Decode cover text from the command line (or stdin) back to the string."""
    p = argparse.ArgumentParser(description="Decode cover text back to the hidden string.")
    p.add_argument("cover", nargs="*", help="cover text (or pipe it on stdin)")
    p.add_argument("--prompt", default="", help="seed prompt to strip from the front first")
    args = p.parse_args(argv)
    cover = " ".join(args.cover) if args.cover else sys.stdin.read()
    if not cover.strip():
        p.print_usage()
        return 1
    cover = strip_prompt(cover, args.prompt)
    morse = cover_to_morse(cover)
    print(f"morse   : {morse!r}")
    print(f"decoded : {morse_to_text(morse)!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

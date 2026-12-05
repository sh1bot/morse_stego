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
carrying no symbol and skipped on decode. Since spec section 17 the rule is
implemented by the annotated word automaton below (_WordAutomaton), shared by
encode and decode: a listed word's symbol is still exactly its terminal
letter's class, but a word whose prefix settles carries the settled class
whatever letters follow, and a word that is neither listed nor an extension
of a settled prefix fails as a carrier (wordtomorse -> "?").

As a tool:

    python3 morse_codec.py "a place where they ... more."
    python3 morse_codec.py "The weather today is a place ... more." --prompt "The weather today is"
    echo "<cover text>" | python3 morse_codec.py
"""

import argparse
import os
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


def _terminal_letter_class(word):
    """The class of a word's terminal letter: its last alphabetic
    character, disregarding any other punctuation ("foo," -> 'o').

    This is the construction input for the terminal automaton's end
    classes, and the fallback rule when no wordlist is available.

    The letter -> class sets are the QWERTY keyboard rows (adopted
    2026-12-05, spec section 23, replacing the 2026-12-03 frequency-
    matched re-spread): the user wanted a partition they could
    memorise, and the rows happen to keep most of the balance -- the
    class shares of natural word endings (Brown corpus, token-
    weighted) stay within a few points of the symbol demand of
    typical English plaintext (~dot 37% / gap 38% / dash 25%).

    Dot   = terminal letter in the TOP row,
            {q, w, e, r, t, y, u, i, o, p}          (~35% of word endings)
    Space = terminal letter in the HOME row,
            {a, s, d, f, g, h, j, k, l}             (~36%)
    Dash  = terminal letter in the BOTTOM row,
            {z, x, c, v, b, n, m}                   (~29%)
    None  = the word contains no letters at all (filler)."""
    last = None
    for c in reversed(word):
        if c.isalpha():
            last = c.lower()
            break
    if last is None:
        return None
    if last in "qwertyuiop":
        return "."
    if last in "asdfghjkl":
        return " "
    return "-"


_NO_END = object()      # sentinel: no listed word ends at this node


class _WordAutomaton:
    """The wordlist as an annotated trie (spec section 17).

    Built over the list's words (lowercased, characters taken
    verbatim -- the list's only non-[a-z] character is the apostrophe
    of its contraction entries, which is an ordinary trie character
    here, so "don'" walks only towards "don't").  Each node carries:

      settled flag     -- every listed completion of this prefix,
                          including a word ending here, agrees on one
                          outcome (a class, or None for the NO-OP
                          outcome: the completions carry nothing);
      settled outcome  -- that agreed outcome, when settled;
      outcome set      -- the classes reachable from here (the
                          settled outcome excluded-None view: NO-OP
                          contributes no class), for open nodes;
      end class        -- the class of the listed word terminating
                          exactly here, if any (None is a real end
                          class: a NO-OP word).

    Construction for the terminal codec: a node's raw outcome set is
    the set of end classes of all its listed completions including
    ending here, and the node is settled iff that set has exactly one
    member.  Children always get higher indices than their parent, so
    one reverse sweep computes every annotation bottom-up.

    classify(word) walks the word's characters: once the walk reaches
    a settled node the remaining characters are all-pass (they must
    still be letters or apostrophes -- junk kills the word even past
    a settled prefix) and the word's class is the settled outcome; a
    word ending at an open node takes that node's end class, or FAILS
    if no word ends there; a word whose walk leaves the graph before
    settling fails.  Failure is the string "?", a poison marker: it
    occupies a symbol slot on decode rather than shifting alignment.
    One trailing comma is stripped before the walk, preserving the
    old shape rule that a comma may decorate any carrier.
    """

    def __init__(self, words, end_class_of):
        children = [{}]
        end = [_NO_END]
        for word in words:
            node = 0
            for ch in word:
                nxt = children[node].get(ch)
                if nxt is None:
                    nxt = len(children)
                    children[node][ch] = nxt
                    children.append({})
                    end.append(_NO_END)
                node = nxt
            end[node] = end_class_of(word)
        outcomes = [None] * len(children)
        raw = [None] * len(children)
        settled = [False] * len(children)
        settled_outcome = [None] * len(children)
        for node in range(len(children) - 1, -1, -1):
            acc = set()
            if end[node] is not _NO_END:
                acc.add(end[node])
            for nxt in children[node].values():
                acc |= raw[nxt]
            raw[node] = acc
            if len(acc) == 1:
                settled[node] = True
                settled_outcome[node] = next(iter(acc))
            outcomes[node] = frozenset(c for c in acc if c is not None)
        self._children = children
        self._end = end
        self._outcomes = outcomes
        self._settled = settled
        self._settled_outcome = settled_outcome
        self.node_count = len(children)

    def classify(self, word):
        """The class `word` carries: ".", "-" or " "; None if it
        carries nothing (no letters at all, or a NO-OP outcome);
        "?" if it fails as a carrier."""
        if not any(c.isalpha() for c in word):
            return None
        w = word[:-1] if word.endswith(",") else word
        node = 0
        for ch in w.lower():
            if self._settled[node]:
                if not (ch.isalpha() or ch == "'"):
                    return "?"
                continue
            node = self._children[node].get(ch)
            if node is None:
                return "?"
        if self._settled[node]:
            return self._settled_outcome[node]
        end = self._end[node]
        if end is _NO_END:
            return "?"
        return end

    def annotation(self, frag):
        """(outcome set, settled, settled outcome) for a fragment:
        the classes it can still seal as, whether its outcome is
        already decided, and that outcome (None for a settled
        NO-OP).  A dead fragment has an empty set and is not settled;
        a fragment ending in a comma is priced by its classification,
        the comma sealing the word as it stands."""
        if frag.endswith(","):
            cls = self.classify(frag)
            if cls in (".", "-", " "):
                return frozenset({cls}), True, cls
            return frozenset(), False, None
        node = 0
        for ch in frag.lower():
            if self._settled[node]:
                outcome = self._settled_outcome[node]
                return (frozenset({outcome}) if outcome is not None
                        else frozenset()), True, outcome
            node = self._children[node].get(ch)
            if node is None:
                return frozenset(), False, None
        if self._settled[node]:
            outcome = self._settled_outcome[node]
            return (frozenset({outcome}) if outcome is not None
                    else frozenset()), True, outcome
        return self._outcomes[node], False, None

    def end_class(self, text):
        """(True, class) if a listed word terminates exactly at
        `text`'s node -- the class may be None, a NO-OP word -- else
        (False, None).  Introspection for tests and diagnostics."""
        node = 0
        for ch in text.lower():
            node = self._children[node].get(ch)
            if node is None:
                return (False, None)
        if self._end[node] is _NO_END:
            return (False, None)
        return (True, self._end[node])


_WORDLIST = None            # None = not loaded yet; False = unavailable
_TERMINAL_AUTOMATON = None


def _wordlist():
    """The words of words.txt beside this file, lowercased, or None
    if the file cannot be read."""
    global _WORDLIST
    if _WORDLIST is None:
        try:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "words.txt")
            with open(path, encoding="utf-8") as fh:
                _WORDLIST = [w.strip().lower() for w in fh if w.strip()]
        except OSError:
            _WORDLIST = False
    return _WORDLIST or None


def terminal_automaton():
    """The shared annotated automaton for the terminal codec, built
    lazily on first use; None when the wordlist is unavailable.  This
    is the single definition of a word's class: the generator's
    scorer (morse_stego) and this module's decoder both read it."""
    global _TERMINAL_AUTOMATON
    if _TERMINAL_AUTOMATON is None:
        words = _wordlist()
        if words is None:
            return None
        _TERMINAL_AUTOMATON = _WordAutomaton(words, _terminal_letter_class)
    return _TERMINAL_AUTOMATON


def classify_word(word):
    """The symbol `word` carries under the terminal codec (spec
    section 17): ".", "-" or " " (gap); None if the word carries
    nothing -- no letters at all (filler), or a NO-OP outcome; "?" if
    the word fails as a carrier.  Without a wordlist, falls back to
    the plain terminal-letter rule, which never fails."""
    auto = terminal_automaton()
    if auto is None:
        return _terminal_letter_class(word)
    return auto.classify(word)


def wordtomorse(word):
    """Map a whole word to its morse symbol: '.', '-', ' ', None or '?'.

    The whole word is passed in (not just its terminal letter) and this is
    the single place both encode and decode decide a symbol, so the two
    sides can never drift apart.  The decision is the section 17
    automaton's (see _WordAutomaton): for a listed word it is exactly the
    class of its terminal letter -- its last alphabetic character, with
    all punctuation disregarded ("foo," -> 'o'; changed 2026-12-03:
    previously the raw last character decided, so a punctuation-final
    word fell through to gap -- that is what made the "word + comma"
    fusion a gap carrier; that trick is retired, punctuation is
    decoration and never carries a symbol itself, and a comma may be
    attached to any carrier without changing its symbol -- "outside,"
    is a dot word, terminal letter 'e').

    None  = the word carries nothing: no letters at all (FILLER --
            legitimate cover text, skipped by cover_to_morse and never
            counted in the offset), or a NO-OP outcome.
    "?"   = the word fails as a carrier: neither a listed word nor an
            extension of a settled prefix.  It poisons any decode it
            appears in rather than shifting the symbol alignment."""
    return classify_word(word)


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
    the words around them. A word that fails as a carrier contributes the
    failure marker '?' (wordtomorse -> "?"), which poisons the decode
    visibly instead of shifting the alignment. A word may be any number of
    LM tokens -- reading words instead of tokens is what lets encode and
    decode meet over the plain string, with no token boundaries to
    preserve."""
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

"""
morse_stego -- hide a string inside plausible LM text, then prove it back out.

Pipeline (all four stages on one command):

    text  --encode-->  morse  --constrained generate-->  LM cover text
          <--decode--  morse  <--reverse-------------

The cover text is generated so that each whitespace *word's* terminal letter
-- its last alphabetic character, punctuation disregarded -- spells one morse
symbol of your string (terminal letter in the keyboard's top row
{q,w,e,r,t,y,u,i,o,p} = dot, in the home row {a,s,d,f,g,h,j,k,l} =
gap, in the bottom row {z,x,c,v,b,n,m} = dash -- the QWERTY-row
alphabets, see morse_codec.wordtomorse; a word with no letters at
all is filler and spells nothing), with a trailing
sentence-ender. We then reverse the
words back to morse and decode, and assert the result equals your (normalized)
input. Because a symbol rides on a whole word -- which may be a couple of LM
tokens -- the reversal reads the plain string and never has to reproduce the
model's tokenization.

The default generator is a frontier search over a real LM (see the design spec
in search-design-spec.md): nothing is committed until a free-running simulation
("sim") completes the whole chain and verifies through the same codec that
decodes covers. Sims follow the model's own distribution with mass-adaptive
token choice; the external decoder scores their progress word by word; a sim
that fails mid-chain leaves its verified prefix behind as a frontier state
("salvage"), with failure memory and rent keeping the frontier honest. The
older word-level backtracking decoder is kept as --search dfs for comparison:
for each morse symbol it builds one ranked list of candidate words -- whole
single-token words AND multi-token fusions together, scored by cumulative
logprob -- then walks them best-first, backing out a whole word when a
position dead-ends. --cap is the longest word (in tokens) the DFS candidate
list may reach; cap=2 is a good default there because commas and other short
tails make better sentences, and the ranking keeps the junk out on its own.

Usage:
    python3 morse_stego.py "SOS"
    python3 morse_stego.py "hello world" --prompt "The weather today is"
    python3 morse_stego.py "secret" --floor -18 --top-k 300

Exit code 0 on a verified round trip, 1 if generation is infeasible (or nothing
encodable), 2 if the round trip does not match.

Requires torch, transformers, tokenizers -- but only the generation step needs
them; the morse codec and --help stay import-light.
"""

import argparse
import heapq
import math
import os
import random
import re
import sys
import time
from functools import lru_cache

from morse_codec import (ENDERS, cover_to_morse, message_words, morse_to_text,
                         normalize, terminal_automaton, text_to_morse,
                         wordtomorse)

# --------------------------------------------------------------------------- #
# The pure, torch-free morse codec lives in morse_codec (imported above) so the
# generator here and the standalone decoder there share one symbol mapping. The
# token classifier below is generation-only and stays here.
# --------------------------------------------------------------------------- #


def _classify(text):
    """Classify a decoded token as ('start'|'cont'|'ender', core) or None.

    start : begins a new word -- one leading space, then any non-space run.
    cont  : continues the current word -- any non-space run, no leading space.
    ender : a bare sentence-ender ('.', '?', '!'), whichever side the space is on.

    A word's content is unconstrained apart from the leading space that marks a
    boundary: since a symbol is read off the last letter, every token before the
    last is free. Only tokens with internal/trailing whitespace are rejected, so
    the decoded text splits back into exactly the words we built. That is the
    token-level view only: whether an assembled string counts as a *finished*
    word is decided separately by _is_complete_word() in word_candidates()."""
    if not text or "�" in text:            # reject partial-UTF-8 byte tokens
        return None
    leading = text[:1] == " "
    core = text[1:] if leading else text
    if not core or any(c.isspace() for c in core):
        return None
    if core in ENDERS:
        return ("ender", core)
    return ("start" if leading else "cont", core)


# --------------------------------------------------------------------------- #
# Word completion gate -- a candidate is only a *word* if it is one.
#
# _classify() above accepts any non-space run as word content, and the
# codec reads a word's class off its letters, so without this gate a
# token sequence is a "complete word" the moment its class matches the
# slot. That admits amputated contractions (" I" + "'" -> "I'", even
# though it is no word at all), fill-in-the-blank runs (" as" +
# "_______"), and BPE fragments that are never standalone words
# (" th", " re", " st"). The gate runs only at acceptance: a
# matching-but-unfinished string stays on the heap and may still grow
# into a real word (" I'" -> "I'd", "I'm"), so contractions remain
# usable as interiors. Only the acceptance decision changes.
#
# Since spec section 17 the gate IS the codec's automaton: a word
# passes iff the automaton assigns it a class -- it settles on the
# walk, or ends at an accepting node. Pure list membership is no
# longer the test (an unlisted extension of a settled prefix passes,
# carrying the settled class; the decoder reads it the same way, the
# automaton being the one definition both sides share). If the
# wordlist is absent the automaton is unavailable and the codec
# falls back to the bare terminal-letter rule, under which every
# lettered word carries a class -- the gate then keeps only its
# "carries nothing" exclusions (no-letter words).
# --------------------------------------------------------------------------- #

_WORDS = None


def _load_words():
    """Wordlist for the completion gate, from words.txt beside this file.

    words.txt is wordfreq's top ~50k English words by modern frequency
    (49,247 after filtering out fragments like th/ing/pre/st that are not
    standalone words; lowercased), so a word is in it because it is common
    in present-day English. It is replaceable: swap in SCOWL, the Brown
    corpus types, or any other list of the same one-word-per-line shape.
    This set is the lexicon the codecs' automata are built over (spec
    section 17): the terminal automaton's in morse_codec, the
    second-letter mode's front automaton below. If the file is absent
    the set is empty and the codecs fall back as described above.
    """
    global _WORDS
    if _WORDS is None:
        _WORDS = set()
        try:
            path = os.path.join(os.path.dirname(__file__), "words.txt")
            with open(path, encoding="utf-8") as f:
                _WORDS = {line.strip().lower() for line in f if line.strip()}
        except OSError:
            pass
    return _WORDS


def _word_class(word, extractor=None):
    """The symbol `word` carries under `extractor`'s codec: a class
    (".", "-" or " "), None if it carries nothing (filler, or a NO-OP
    outcome), or the failure marker "?" if it is not a carrier.
    Extractors with a classify method (both built-in word codecs)
    answer directly; anything else falls back to the terminal codec."""
    if extractor is not None:
        classify = getattr(extractor, "classify", None)
        if classify is not None:
            return classify(word)
    return wordtomorse(word)


def _is_complete_word(word, extractor=None):
    """True if `word` may be emitted as a finished cover word: the
    active codec's automaton assigns it a class (spec section 17) --
    the word settles on the walk, or ends at an accepting node.
    `extractor` selects the codec; the terminal codec is the default."""
    return _word_class(word, extractor) in (".", "-", " ")


# --------------------------------------------------------------------------- #
# Language model -- loaded lazily so the codec above and --help stay torch-free.
# --------------------------------------------------------------------------- #

# Any Hugging Face causal-LM id or a local model directory works via --model /
# MORSE_MODEL -- switch models entirely through the normal HF interface. A better
# base model (byte-level BPE like Qwen2.5 or Llama-3, so word starts carry a
# leading space) makes the cover text far more lucid; --device / --dtype control
# where and how it runs.
MODEL_NAME = os.environ.get("MORSE_MODEL", "distilgpt2")
# A model the user NAMED -- via --model or MORSE_MODEL -- is explicit:
# if it cannot be loaded, the run fails loudly (ModelLoadError) rather
# than silently falling back to the offline tiny GPT-2 and producing a
# run on the wrong model. Only the unnamed default keeps the fallback.
MODEL_EXPLICIT = bool(os.environ.get("MORSE_MODEL"))
MODEL_DEVICE = os.environ.get("MORSE_DEVICE")            # None -> auto-detect
MODEL_DTYPE = os.environ.get("MORSE_DTYPE")              # None -> auto by device
TRUST_REMOTE_CODE = os.environ.get("MORSE_TRUST_REMOTE_CODE", "") not in ("", "0")
_MODEL = None


def _resolve_device():
    if MODEL_DEVICE:
        return MODEL_DEVICE
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ModelLoadError(RuntimeError):
    """An explicitly requested model (--model / MORSE_MODEL) could not be
    loaded. Raised instead of falling back: a run on the wrong model is
    worse than no run. main() turns it into a clean error exit."""


def get_model():
    """Return (tokenizer, model), loading once. Any HF causal LM named by --model /
    MORSE_MODEL (or a local directory), else the trained tiny GPT-2 from
    offline_model -- only the text quality differs, the constraints are enforced
    identically either way.

    The offline fallback applies ONLY to the unnamed default model. A model
    the user explicitly named that fails to load -- gated repo, typo, a
    missing quantisation backend -- raises ModelLoadError instead of
    silently producing a run on the tiny GPT-2.

    The local Hugging Face cache is tried first with no network call, so once a
    model has been fetched later runs load it silently. Set HF_HOME to a
    persistent cache. The model is placed on --device (auto: cuda/mps/cpu) at a
    dtype that suits it (bf16/fp16 on GPU, fp32 on CPU to avoid half-precision CPU
    ops); override with --dtype."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = _resolve_device()
    common = {"trust_remote_code": True} if TRUST_REMOTE_CODE else {}
    load = dict(common)
    if MODEL_DTYPE:
        load["dtype"] = getattr(torch, MODEL_DTYPE)
    elif device != "cpu":                        # half precision only off the CPU
        load["dtype"] = (torch.bfloat16 if device == "cuda"
                         and torch.cuda.is_bf16_supported() else torch.float16)

    def _load(local_only):
        kw = {"local_files_only": True} if local_only else {}
        tok = AutoTokenizer.from_pretrained(MODEL_NAME, **kw, **common)
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **kw, **load)
        return tok, model

    real = True
    try:                                         # 1) local cache/dir -- no network
        tok, model = _load(True); via = "local files"
    except Exception:
        try:                                     # 2) download, populating the cache
            tok, model = _load(False); via = "download"
        except Exception as e:                   # 3) offline trained tiny GPT-2
            if MODEL_EXPLICIT:
                raise ModelLoadError(
                    f"could not load the model you asked for: {MODEL_NAME!r} "
                    f"({type(e).__name__}: {e}). Not falling back to another "
                    "model. If it is gated, accept its licence on the Hugging "
                    "Face hub and make a token available (HF_TOKEN or "
                    "`hf auth login`); if the checkpoint needs a backend "
                    "package (e.g. an AWQ/GPTQ build), install that first."
                ) from e
            from offline_model import load_offline_model
            print(f"[no HF access ({type(e).__name__}); using offline tiny GPT-2 — "
                  f"text is gibberish but constraints are real]\n")
            tok, model = load_offline_model(); real = False
    if real:
        model.to(device)
        print(f"[loaded {MODEL_NAME} from {via} on {model.device}]\n")
        _warn_if_word_boundaries_unclear(tok)
    model.eval()
    _MODEL = (tok, model)
    return _MODEL


def _warn_if_word_boundaries_unclear(tok):
    """The word split keys on a leading space marking each word start; byte-level
    BPE tokenizers (GPT-2, Qwen2.5, Llama-3) satisfy this, some SentencePiece ones
    do not. Warn rather than fail, since only text quality is at stake."""
    try:
        pieces = [tok.decode([i]) for i in tok(" one two three")["input_ids"]]
    except Exception:
        return
    if not any(p.startswith(" ") for p in pieces):
        print("[warning: this tokenizer doesn't mark word starts with a leading "
              "space, so the word split may misbehave -- prefer a byte-level BPE "
              "model such as Qwen2.5 or Llama-3]\n")


@lru_cache(maxsize=None)
def _text(token_id):
    """Decoded text for a single token id (cached; decoding is the hot cost)."""
    return get_model()[0].decode([token_id])


def _next_logprobs(ids):
    """Next-token log-probabilities over the whole vocab, given a full id context."""
    import torch
    import torch.nn.functional as F
    _, model = get_model()
    with torch.no_grad():
        inp = torch.tensor([ids], device=model.device)
        logits = model(inp).logits[0, -1]
    return F.log_softmax(logits.float(), dim=-1)


# --------------------------------------------------------------------------- #
# Backtracking constrained decoder.
# --------------------------------------------------------------------------- #

def word_candidates(ids, matches, ender, cap, top_k, floor, banned, rng,
                    temperature, max_passes, gate=None):
    """Ranked candidate *words* for the next position: each (added_ids, logp, word).

    A candidate is a word-start token plus up to cap-1 continuation tokens whose
    assembled form `matches` the position (its morse symbol, or a sentence-ender
    when `ender`) AND passes the completion gate (`gate`, default
    _is_complete_word() under the terminal codec; the frontier's guided and
    finisher steps pass the active codec's gate, so second-letter mode
    candidates are judged by its automaton). Words of every length are
    gathered into ONE list and ranked by cumulative logprob, so a natural fusion
    ("outside"+"," -- the comma is decoration under the terminal-letter
    definition; the fused form spells the same dot) can outrank a single word,
    while a poor one
    ("for"+"no") cannot outrank a good single word. A string that matches the
    symbol but is not a complete word (" I'", an amputated contraction) is not accepted; it
    stays on the heap to grow into a real word instead. We deepen (extend the
    best not-yet-matching openings) up to `max_passes` forward passes, so a
    common position costs a single pass but fusions still get a fair hearing."""
    if gate is None:
        gate = _is_complete_word
    found = []
    heap = [(0.0, 0, [], "")]                # (-logp, tiebreak, added_ids, word)
    tie = passes = 0
    while heap and passes < max_passes:
        neg, _, added, word = heapq.heappop(heap)
        logp, ntok = -neg, len(added)
        pairs = _topk_pairs(_next_logprobs(ids + added), top_k)
        passes += 1
        for v, i in pairs:
            if v < floor or i in banned:
                continue
            cls = _classify(_text(i))
            if cls is None:
                continue
            kind, core = cls
            if ntok == 0:                    # the token that opens the word
                if kind != ("ender" if ender else "start"):
                    continue
                nword = core
            else:                            # a continuation of the opening
                if kind != "cont":
                    continue
                nword = word + core
            nlogp = logp + v
            if matches(nword):
                if ender or gate(nword):
                    found.append((added + [i], nlogp, nword))
                elif ntok + 1 < cap:
                    # Matches the symbol but is not a finished word (" I'" for a
                    # gap): keep growing it -- it may complete as "I'd" / "I'm".
                    tie += 1
                    heapq.heappush(heap, (-nlogp, tie, added + [i], nword))
            elif not ender and ntok + 1 < cap:
                tie += 1
                heapq.heappush(heap, (-nlogp, tie, added + [i], nword))
    if rng is None:
        found.sort(key=lambda c: c[1], reverse=True)
    else:                                    # Gumbel-top-k over whole words, at T
        found.sort(key=lambda c: c[1] / temperature - math.log(-math.log(
            min(max(rng.random(), 1e-9), 1 - 1e-9))), reverse=True)
    return found[:top_k]


def word_search(prompt, morse, cap=1, top_k=200, floor=-18.0, budget=50_000,
                seed=None, temperature=1.0):
    """Word-level best-first DFS. Fill positions 0..m-1 (one word per morse symbol)
    then a trailing sentence-ender, each from word_candidates() ranked by
    cumulative logprob, backtracking a whole word when a position runs dry.

    Returns (text, cover, total_logp, ok); `cover` is the generated continuation."""
    tok, _ = get_model()
    banned = set(tok.all_special_ids or [])
    rng = random.Random(seed) if seed is not None else None
    start = tok(prompt, return_tensors=None)["input_ids"]
    ids = list(start)
    m = len(morse)
    max_passes = 4 * cap                     # 1 opening pass + fusion deepening

    def frame_for(pos):
        if pos < m:
            sym = morse[pos]
            return word_candidates(ids, lambda w: wordtomorse(w) == sym, False,
                                   cap, top_k, floor, banned, rng, temperature,
                                   max_passes)
        return word_candidates(ids, lambda w: w.strip() in ENDERS, True,
                               cap, top_k, floor, banned, rng, temperature,
                               max_passes)

    added, logps, frames = [], [], [frame_for(0)]
    steps = 0
    while True:
        frame = frames[-1]
        if not frame:                        # dead-end -> back out one word
            if not added:
                return tok.decode(start), "", 0.0, False
            for _ in added.pop():
                ids.pop()
            logps.pop()
            frames.pop()
            continue
        if (steps := steps + 1) > budget:
            return tok.decode(ids), tok.decode(ids[len(start):]), sum(logps), False
        add_ids, lp, word = frame.pop(0)
        ids += add_ids
        added.append(add_ids)
        logps.append(lp)
        if len(added) > m:                   # just placed the ender -> done
            return tok.decode(ids), tok.decode(ids[len(start):]), sum(logps), True
        frames.append(frame_for(len(added)))


# --------------------------------------------------------------------------- #
# Frontier search -- best-first over states, expansions are free-running sims.
#
# This replaces the DFS above as the default search (the DFS stays behind
# --search dfs, for comparison). The structural differences, per the design
# spec (search-design-spec.md):
#
# - Nothing is committed, and no prefix is privileged, until a sim completes
#   the whole chain and verifies through the external decoder (cover_to_morse
#   / wordtomorse from morse_codec -- the same code that checks finished
#   covers), not through the generator's internal match predicate.
# - Evaluation is three-valued (MATCH / MISMATCH / OPEN) and works on
#   STRINGS, not words (spec 5d): words are not reflected in token
#   boundaries -- a token may contain several words, a word may span
#   several tokens, punctuation may be its own token -- so _string_score
#   takes a whole string and reports how much of it decodes consistently
#   with the chain, how much progress that prefix earns, and whether the
#   remainder failed or is merely open. The sim localises failure to a
#   token by re-scoring after each token it applies.
# - The DFS prices an OPEN fragment by committing to a completion and
#   recursing, which is where its rewinds come from; here OPEN is priced by
#   simulation on copies of a state, so there is nothing to rewind.
# - A sim that fails mid-chain deposits its verified prefix as a new frontier
#   state ("salvage"): the alternatives a failure needs are usually different
#   histories, not different next tokens. Salvage is re-scored on its own
#   terms, carries failure memory (the first token of the continuation that
#   failed from it is excluded on a retry), and pays rent per failed attempt
#   so a strong-but-doomed prefix cannot monopolise the frontier.
# - Token choice inside a sim is mass-adaptive (take tokens in descending
#   probability until their cumulative mass reaches --mass-cutoff), not a
#   fixed top-n: where the top-1 token holds nearly all the mass the live
#   candidate set has exactly one member, and where the distribution is
#   genuinely flat it has dozens.
# - The search is codec-agnostic (spec 5b): it consumes a symbol chain and
#   an extractor -- feed(word) -> symbol | None, where None means the word
#   is filler (legitimate cover text carrying no symbol, earning no
#   progress and never counted in the offset). The morse instances
#   are _MorseExtractor (terminal letters) and _SecondExtractor
#   (second letters, spec section 18) below, plus the character-based
#   letters instance; the search's inner logic goes through that
#   interface, never to wordtomorse directly.
# --------------------------------------------------------------------------- #


class _MorseExtractor:
    """The morse instance of the extractor interface (spec 5b/5c).

    feed(word) returns the symbol the word yields under the terminal
    codec -- since spec section 17, the annotated automaton's verdict
    (see morse_codec._WordAutomaton): the class of its terminal letter
    for a listed word, the settled class for a word whose prefix
    settles, or None if the word carries nothing (no letters at all --
    filler -- or a NO-OP outcome). A word that is not a carrier yields
    the failure marker "?", which the scorer treats as a failed word.
    classify() is the same judgement without the transducer framing,
    and `automaton` exposes the shared automaton itself to the
    search's fragment queries. This instance is memoryless; the
    interface is stateful in general (a running-hash scheme, say,
    would carry state between feed() calls), so feed() is only ever
    called in cover order, once per completed word.

    The sim-facing surface built on this interface is _string_score (spec
    5d): the sim never feeds words itself, it hands whole strings to the
    scorer, which is where feed() is called."""

    # Padding symbols (spec section 16): the codec's don't-care set --
    # symbols that may appear after the message without changing its
    # meaning. For morse that is {gap}: a gap only separates, it never
    # starts a letter, so a tail of gaps decodes to nothing but breaks.
    # The declaration lives HERE, on the codec, because don't-care is a
    # property of the decoder; the search asks the extractor for it and
    # never hardcodes the gap symbol itself.
    padding_symbols = frozenset({" "})

    @property
    def automaton(self):
        return terminal_automaton()

    def classify(self, word):
        return wordtomorse(word)

    def feed(self, word):
        return wordtomorse(word)


class _LettersExtractor:
    """The letters instance of the extractor interface (spec 5e).

    Where the morse instance is word-based, this one is character-based:
    feed_char(ch) returns the symbol a single character yields -- the
    marker letters (cfg.letters, dot/dash/gap order) map to their
    symbols, everything else is filler (None) -- and chain(text) is the
    decoding scan over a whole string. The function-level machinery
    (_letter_score / letters_chain) predates this class; the class wraps
    it so the letters codec, too, presents the extractor interface --
    in particular the padding declaration.

    Padding symbols (spec section 16): the EMPTY set. A letters cover
    ends at the completing prefix, so it has no tail at all; and no
    marker is a don't-care symbol -- any marker past the message would
    be extra data. A codec with no padding symbols simply requires
    symbol-free tails."""

    padding_symbols = frozenset()

    def __init__(self, letters="jqz"):
        self.letters = letters

    def feed_char(self, ch):
        return letters_chain(ch, self.letters) or None

    def chain(self, text):
        return letters_chain(text, self.letters)


# The second-letter mode's letter classes (spec section 18, replaced
# by the QWERTY-row alphabets of spec section 23): the top row is dot
# here too -- second mode takes priority, per the user's ruling, and
# the two modes are made consistent in the way that is best for
# second letters, so only the home and bottom rows trade gap and
# dash between modes. Measured distribution of second letters in
# ordinary text (Brown corpus, token-weighted): dot (top row)
# ~40.1% / gap (bottom row) ~34.1% / dash (home row) ~25.8%. The two
# modes' supplies are not within a point of each other, so
# _CLASS_SHARE is a stated compromise between them (see there).
_SECOND_DOT = frozenset("qwertyuiop")
_SECOND_GAP = frozenset("zxcvbnm")


def _second_letter_class(ch):
    """The section 18 class of a letter in second position."""
    if ch in _SECOND_DOT:
        return "."
    if ch in _SECOND_GAP:
        return " "
    return "-"


class _FrontAutomaton:
    """The front construction of spec sections 17-18: the wordlist
    keyed on a word's first two letters.

    A node at depth 2 is settled BY FIAT, with the second letter's
    class as its settled outcome -- the class is a function of the
    second letter alone, so every completion of a live pair agrees by
    construction. Depth-1 nodes are never settled, whatever their
    outcome set: a word ENDING at depth 1 is too short to carry, not
    a carrier of whatever class its continuations would agree on.
    Settledness is the explicit flag, not a property of the set's
    size -- the case spec section 17 added the flag for. Deeper
    letters are all-pass. Only the live (first, second) pairs and
    each first letter's reachable classes are stored: the annotation
    the search needs, without a full trie. The production mapping
    never produces a settled NO-OP here (every letter is in one of
    the three classes); the annotation protocol still carries the
    outcome as a separate value so it could.

    classify/annotation follow the same protocol as
    morse_codec._WordAutomaton, with the front codec's filler rule:
    fewer than two letters is filler (None), never failure -- a short
    word is a skip, like punctuation. A word whose first two letters
    are not a live pair fails as a carrier ("?"); non-letter junk in
    the word fails it too. One trailing comma is disregarded, as in
    the terminal codec."""

    def __init__(self, words):
        pairs = {}
        first = {}
        for word in words:
            letters = [c for c in word if c.isalpha()]
            if len(letters) < 2:
                continue
            cls = _second_letter_class(letters[1])
            pairs[(letters[0], letters[1])] = cls
            first.setdefault(letters[0], set()).add(cls)
        self._pairs = pairs
        self._first = {k: frozenset(v) for k, v in first.items()}
        all_classes = set()
        for v in first.values():
            all_classes |= v
        self._root = frozenset(all_classes)

    def classify(self, word):
        """The class of `word`'s second letter; None for filler
        (fewer than two letters, or no letters at all); "?" for a
        word whose first two letters leave the graph."""
        if not any(c.isalpha() for c in word):
            return None
        w = word[:-1] if word.endswith(",") else word
        if not all(c.isalpha() or c == "'" for c in w):
            return "?"
        letters = [c for c in w.lower() if c.isalpha()]
        if len(letters) < 2:
            return None
        cls = self._pairs.get((letters[0], letters[1]))
        return cls if cls is not None else "?"

    def annotation(self, frag):
        """(outcome set, settled, settled outcome) for a fragment --
        the same protocol as _WordAutomaton.annotation. A fragment
        with two or more letters is already settled (its outcome is
        its second letter's class) or dead (empty set, not settled);
        a one-letter fragment is open with its first letter's
        reachable classes."""
        if frag.endswith(","):
            cls = self.classify(frag)
            if cls in (".", "-", " "):
                return frozenset({cls}), True, cls
            return frozenset(), False, None
        if not all(c.isalpha() or c == "'" for c in frag):
            return frozenset(), False, None
        letters = [c for c in frag.lower() if c.isalpha()]
        if len(letters) >= 2:
            cls = self._pairs.get((letters[0], letters[1]))
            if cls is None:
                return frozenset(), False, None
            return frozenset({cls}), True, cls
        if len(letters) == 1:
            return self._first.get(letters[0], frozenset()), False, None
        return self._root, False, None


_FRONT_AUTOMATON = None


def _front_automaton():
    """The second-letter mode's front automaton, built lazily over
    the wordlist on first use."""
    global _FRONT_AUTOMATON
    if _FRONT_AUTOMATON is None:
        _FRONT_AUTOMATON = _FrontAutomaton(_load_words())
    return _FRONT_AUTOMATON


class _SecondExtractor:
    """The second-letter instance of the extractor interface (spec
    section 18): a word carries the class of its SECOND letter;
    words with fewer than two letters are filler (a skip, like
    punctuation -- "a" and "I" are legitimate cover text earning
    nothing); a word whose first two letters are not a live pair in
    the wordlist fails as a carrier ("?").

    Padding symbols: {gap}, as in terminal mode -- the morse chain
    layer is unchanged, so a cover may end with whole gap words past
    the chain's end."""

    padding_symbols = frozenset({" "})

    @property
    def automaton(self):
        return _front_automaton()

    def classify(self, word):
        return self.automaton.classify(word)

    def feed(self, word):
        return self.classify(word)


_EXTRACTOR = _MorseExtractor()


class _FrontierState:
    """One frontier state (spec section 3.1).

    ids holds the full token context (prompt + committed words + any pending
    fragment); contexts are plain lists of ints -- there is deliberately no
    KV cache, so copying a state is cheap. logp/ntok cover only the tokens
    after the prompt (the prompt is given, not generated). escape/next_mass
    are the viability estimate of section 3.4, computed once at deposit."""

    __slots__ = ("ids", "base", "offset", "pending", "frag_logp", "frag_ntok",
                 "logp", "ntok", "excluded", "attempts", "escape", "next_mass",
                 "guided", "finished")

    def __init__(self, ids, base, offset=0, pending="", frag_logp=0.0,
                 frag_ntok=0, logp=0.0, ntok=0, excluded=(), attempts=0,
                 guided=False, finished=False):
        self.ids = list(ids)
        self.base = base                  # len(prompt ids); cover starts here
        self.offset = offset              # chain symbols earned (== words in)
        self.pending = pending            # trailing incomplete word fragment
        self.frag_logp = frag_logp        # logprob of the pending fragment
        self.frag_ntok = frag_ntok        # tokens in the pending fragment
        self.logp = logp                  # cumulative logprob after the prompt
        self.ntok = ntok                  # tokens after the prompt
        self.excluded = set(excluded)     # failure memory: first-token ids
        self.attempts = attempts          # failed sims launched from here
        self.escape = None                # section 3.4 estimate, set at deposit
        self.next_mass = None             # M for the next symbol, at deposit
        self.guided = guided              # section 13: a guided step (one
                                          # word_candidates call) has already
                                          # been spent from this state
        self.finished = finished          # section 14: a finisher step has
                                          # already been tried from this
                                          # state (one symbol left, no
                                          # candidate verified)

    def key(self):
        return tuple(self.ids)


class _SimResult:
    """Outcome of one sim: kind is 'complete', 'failed', 'stalled', 'open'
    or 'noop'.

    For 'failed'/'stalled'/'open', state is the raw salvage / advanced
    state (escape not yet estimated; the frontier computes it at deposit).
    For 'complete', ids and logp describe the finished cover. `settled`
    holds the states the sim settled along the way (spec section 12):
    one per new progress high it reached, each the verified prefix at
    that point -- deposited by frontier_search alongside the result
    state for every non-complete outcome."""

    __slots__ = ("kind", "state", "ids", "logp", "settled")

    def __init__(self, kind, state=None, ids=None, logp=0.0, settled=()):
        self.kind = kind
        self.state = state
        self.ids = ids
        self.logp = logp
        self.settled = list(settled)


def _frontier_cfg(seed=None, temperature=1.0, cap=2, top_k=200, floor=-18.0,
                  sim_tokens=256, mass_cutoff=0.95, alpha=1.0, beta=1.0,
                  rent=0.5, lookahead=3, frontier_max=None, stall_tokens=32,
                  settle_advance=4, ratchet_window=8,
                  guide_after=3, guide_words=3,
                  mode="terminal", letters="jqz",
                  cursor=True, locality_window=8, locality_margin=1.0):
    """Bundle the frontier search's parameters into one object.

    tok/banned are filled in by frontier_search once the model is loaded;
    rng (from --seed) is what makes sim sampling reproducible."""
    class _Cfg:
        pass
    cfg = _Cfg()
    cfg.rng = random.Random(seed) if seed is not None else None
    cfg.temperature = temperature
    cfg.cap = cap
    cfg.top_k = top_k
    cfg.floor = floor
    cfg.sim_tokens = sim_tokens
    cfg.stall_tokens = stall_tokens
    cfg.mass_cutoff = mass_cutoff
    cfg.alpha = alpha
    cfg.beta = beta
    cfg.rent = rent
    cfg.lookahead = lookahead
    cfg.frontier_max = frontier_max
    cfg.settle_advance = settle_advance   # section 12: early stop (0 = off)
    cfg.ratchet_window = ratchet_window   # section 12: ratchet (0 = off)
    cfg.guide_after = guide_after         # section 13: guided steps (0 = off)
    cfg.guide_words = guide_words         # section 13: candidates per step
    cfg.tok = None
    cfg.banned = set()
    cfg.extractor = None                  # set by frontier_search (spec 5b)
    cfg.mode = mode                       # "terminal" / "second" (word
                                          # modes) or "letters" (5e)
    cfg.letters = letters                 # marker letters, dot/dash/gap order
    cfg.cursor = cursor                   # section 19: one shared KV cache
    cfg.locality_window = locality_window  # section 19: pop-time window
    cfg.locality_margin = locality_margin  # section 19: the window may
                                          # only choose among states
                                          # within this score margin of
                                          # the batch's best
    cfg.cursor_state = _Cursor() if cursor else None
    return cfg


def _automaton_for(extractor):
    """The annotated automaton behind `extractor`'s codec (spec
    section 17), or None when the wordlist is unavailable. Extractors
    without an automaton fall back to the terminal codec's -- the
    pre-section-17 behaviour, when every fragment query was priced by
    the terminal wordlist scan regardless of the active extractor."""
    if extractor is not None:
        auto = getattr(extractor, "automaton", None)
        if auto is not None:
            return auto
    return terminal_automaton()


def _fragment_annotation(frag, extractor=None):
    """(outcome set, settled, settled outcome) for a pending fragment,
    from the active codec's automaton (spec section 17): the outcome
    set is the classes the fragment can still seal as; a settled
    fragment's outcome is already decided (the settled outcome, None
    for a settled NO-OP); a fragment that leaves the graph has an
    empty outcome set and is not settled. Without an automaton
    (wordlist unavailable), the fragment is priced by classification
    alone: a classifiable fragment is its own singleton."""
    auto = _automaton_for(extractor)
    if auto is None:
        cls = _word_class(frag, extractor)
        if cls in (".", "-", " "):
            return frozenset({cls}), True, cls
        return frozenset(), False, None
    return auto.annotation(frag)


def _possible_classes(frag, extractor=None):
    """Carrier symbol classes a pending fragment can still complete to:
    the outcome set of the fragment's node in the active codec's
    annotated automaton (spec section 17). A settled fragment yields
    its singleton outcome; a fragment with no node yields the empty
    set. Filler is not a class here: a fragment with no letters can
    always complete as filler instead, which the deposit prune and
    the escape estimator treat separately.

    Before section 17 this scanned the wordlist per fragment (and was
    lru_cached against the scan's cost); the walk returns the same
    sets, with one deliberate exception: past a settled prefix the old
    scan found no listed completions and answered the empty set,
    where the automaton answers the settled class -- the settled
    semantics themselves, which the decoder shares."""
    frag = frag.strip()
    if not frag:
        return frozenset((".", "-", " "))
    return _fragment_annotation(frag, extractor)[0]


def _judge_word(word, chain, pos, extractor):
    """Judge one COMPLETED word against the chain at `pos` (spec 5d).

    Returns "earn" (a carrier whose class is chain[pos]), "ok"
    (filler: the word carries nothing, so it is consistent and earns
    nothing), or "fail" (a word that is not a carrier under the
    codec's automaton, yields the wrong symbol, or arrives after the
    chain is already complete -- an extra, unaligned carrier). The
    classification is the automaton's (spec section 17), the same one
    the decoder applies; extractors without a classify method are
    judged by feed() plus the completion gate, as before."""
    if hasattr(extractor, "classify"):
        sym = extractor.classify(word)
        if sym is None:
            return "ok"
        if sym not in (".", "-", " "):
            return "fail"
    else:
        sym = extractor.feed(word)
        if sym is None:
            return "ok"
        if not _is_complete_word(word):
            return "fail"
    if pos >= len(chain) or sym != chain[pos]:
        return "fail"
    return "earn"


def _string_score(text, chain, offset, extractor):
    """Score a STRING against the chain (spec 5d): the evaluator's unit.

    Returns (longest_len, progress, shortest_len):
    - longest_len -- the longest prefix of `text` that decodes consistently
      with the chain from `offset`. There is no separate "open" signal: a
      trailing fragment that has produced no symbol yet has NOT failed, so
      it is simply inside this prefix; longest_len < len(text) means
      something after the prefix failed, longest_len == len(text) means
      nothing has failed yet.
    - progress -- how many chain symbols that prefix earns.
    - shortest_len -- the shortest prefix earning the SAME progress: the
      point at which the last symbol was actually earned (a carrier word's
      completion point -- just past the whitespace that seals it, or just
      past the first sentence-ender that terminates it). Everything
      between shortest_len and longest_len -- the open fragment, any
      filler after the last carrier -- earned nothing, so tokens lying
      beyond shortest_len may be thrown away without losing progress.

    Word completion is read off the string itself, never token boundaries:
    a word (a maximal non-whitespace run) is complete once followed by
    whitespace in the string; the trailing unterminated word is the
    pending fragment and is not judged -- with one exception, mirroring
    the codec: a trailing word ending in sentence-enders is judged on its
    stripped form, because cover_to_morse strips trailing enders before
    splitting (so " the." earns the dot for "the"). Filler -- no-letter
    words, stray punctuation such as a comma arriving as its own word --
    is consistent and earns no progress."""
    pos = offset
    shortest = 0
    for match in re.finditer(r"\S+", text):
        s, e = match.span()
        word = match.group()
        if e == len(text):
            # Trailing unterminated word: the pending fragment, unjudged --
            # unless sentence-enders terminate it (see docstring).
            stripped = word
            while stripped and stripped[-1] in ENDERS:
                stripped = stripped[:-1]
            if stripped and stripped != word:
                verdict = _judge_word(stripped, chain, pos, extractor)
                if verdict == "fail":
                    return s, pos - offset, shortest
                if verdict == "earn":
                    pos += 1
                    shortest = s + len(stripped) + 1
                return len(text), pos - offset, shortest
            return len(text), pos - offset, shortest
        verdict = _judge_word(word, chain, pos, extractor)
        if verdict == "fail":
            return s, pos - offset, shortest
        if verdict == "earn":
            pos += 1
            shortest = e + 1              # just past the sealing whitespace
    return len(text), pos - offset, shortest


def _letter_score(text, chain, offset, letters):
    """Score a STRING in letters mode (spec 5e): the same contract as
    _string_score -- (longest_len, progress, shortest_len) -- but the
    extractor is character-based, not word-based. Each chain symbol is one
    distinct rare letter (`letters` maps dot/dash/gap, in that order),
    occurring anywhere in the string, with no regard to word position:

    - a character equal to the marker for the next needed symbol earns
      progress and sets shortest_len just past it;
    - any other non-marker character is filler: inside longest_len, no
      progress;
    - a marker for a DIFFERENT symbol -- or any marker once the chain is
      already complete -- ends longest_len just before it (failure).

    Matching is case-insensitive -- a sentence-initial 'J' counts -- a
    deliberate choice: case is presentation, not content, in this mode,
    just as it is in morse itself. No word gate, no word boundaries."""
    markers = {letters[0].lower(): ".", letters[1].lower(): "-",
               letters[2].lower(): " "}
    pos = offset
    shortest = 0
    for i, ch in enumerate(text):
        sym = markers.get(ch.lower())
        if sym is None:
            continue                      # filler: consistent, no progress
        if pos < len(chain) and sym == chain[pos]:
            pos += 1
            shortest = i + 1
        else:
            return i, pos - offset, shortest
    return len(text), pos - offset, shortest


def _score_text(text, chain, offset, cfg):
    """Dispatch to the active mode's string scorer (spec 5d terminal /
    5e letters): both share the (longest, progress, shortest) contract, so
    the sim machinery below is scorer-agnostic."""
    if cfg.mode == "letters":
        return _letter_score(text, chain, offset, cfg.letters)
    return _string_score(text, chain, offset, cfg.extractor)


def letters_chain(text, letters):
    """Extract the symbol chain a letters-mode cover carries (spec 5e):
    filter the text to marker letters (case-insensitive) and map each
    back to its symbol (dot/dash/gap per `letters`, in that order). This
    is the decoding scan of the spec -- everything that is not a marker
    is filler and drops out."""
    markers = {letters[0].lower(): ".", letters[1].lower(): "-",
               letters[2].lower(): " "}
    return "".join(sym for ch in text
                   if (sym := markers.get(ch.lower())) is not None)


def decode_cover_letters(cover, letters="jqz"):
    """Letters-mode cover text -> hidden string, in one call (the
    letters-mode counterpart of morse_codec.decode_cover)."""
    return morse_to_text(letters_chain(cover, letters))


def _cover_symbols(text, extractor):
    """Decode a cover text to its symbol LIST (spec section 14): one
    symbol per carrier word, read with the codec's own machinery --
    message_words strips the trailing sentence-ender (the postcondition
    slot, not part of the message) and the extractor's feed classifies
    each remaining word, filler (feed -> None) skipped. Working at the
    symbol-list level, not on the joined morse string, keeps the
    comparison positional: one list entry per carrier word, so the
    letter/word-gap structure can never smear symbols into a false
    prefix."""
    return [sym for word in message_words(text)
            if (sym := extractor.feed(word)) is not None]


def _verify_cover_prefix(text, morse, cfg):
    """Cover verification (spec sections 14-16): True iff `text`'s
    decoded symbol stream is the chain, followed by nothing but
    padding symbols.

    DECODER CONTRACT: the decoder reads the chain's symbols as the
    message; after them, only PADDING symbols may follow -- the
    don't-care set the codec declares on its extractor (spec section
    16: for morse, {gap}, since a gap only separates and never starts
    a letter; another codec might declare an idle symbol, or none).
    Don't-care is a property of the decoder, so the declaration lives
    on the extractor and this verifier asks it -- the search itself
    stays alphabet-agnostic. A stream ending exactly at the chain
    passes trivially. The prize for the strict tail: an accepted
    cover's WHOLE-stream decode is exactly the plaintext plus
    trailing breaks, so the artefact no longer depends on the reader
    using a prefix decoder. cover_to_morse itself is unchanged; the
    comparison lives here, in the frontier's verifier. (Letters mode
    keeps its own exact check where its sims complete: a letters
    cover ends AT the completing prefix, and its extractor declares
    an empty padding set, consistently.)

    The closing word break inside the chain (spec section 15) is
    what closes the message's final letter; the padding condition
    here is a separate, stronger requirement on the WHOLE tail --
    not merely a boundary rule on the next symbol, which section 15
    rejected as the wrong shape when the tail was still free. Under
    section 16 the tail is not free: symbol-bearing noise past the
    break, however harmless to a prefix reader, fails verification."""
    symbols = _cover_symbols(text, cfg.extractor)
    if symbols[:len(morse)] != list(morse):
        return False
    padding = getattr(cfg.extractor, "padding_symbols", frozenset())
    return all(sym in padding for sym in symbols[len(morse):])

def _validate_letters(letters):
    """Validate --letters: exactly 3 distinct alphabetic characters, in
    dot/dash/gap order. Distinctness is case-insensitive (matching is),
    so 'JjQ' is as invalid as 'jjq'. Returns the string unchanged."""
    if (len(letters) != 3 or not letters.isalpha()
            or len({c.lower() for c in letters}) != 3):
        raise ValueError("--letters must be exactly 3 distinct alphabetic "
                         f"characters (dot, dash, gap), got {letters!r}")
    return letters


def _trailing_fragment(text):
    """The pending fragment of a consistent text: its trailing unterminated
    word, or "" if the text ends with whitespace or with a word the scorer
    has already judged (a sentence-ender-terminated word)."""
    if not text or text[-1].isspace():
        return ""
    frag = re.search(r"\S+$", text).group()
    stripped = frag
    while stripped and stripped[-1] in ENDERS:
        stripped = stripped[:-1]
    if stripped and stripped != frag:
        return ""                         # ender-terminated: already judged
    return frag


def _token_candidates(ids, want):
    """The `want` best next tokens as (logp, token_id) pairs, best first."""
    return _topk_pairs(_next_logprobs(ids), want)


# --------------------------------------------------------------------------- #
# Per-sim distribution sources. A sim needs, at each of its positions, the
# next-token distribution -- repeatedly, at increasing widths (the
# mass-adaptive widening loop in _choose_token). A source provides exactly
# that: prime(ids) fixes the starting position, topk(want) reads the
# CURRENT distribution (repeatable at any width, never another model pass),
# advance(token_id) moves one position on. Two backends: a KV-cached one
# over the real model, and a fallback over the plain _next_logprobs path.
# --------------------------------------------------------------------------- #

class _LogVec:
    """A log-probability vector with a torch tensor's .topk() shape,
    computed in pure python. Only used when torch is unavailable (fake
    models in the stub harness); the real path keeps torch tensors."""

    class _Row:
        def __init__(self, xs):
            self._xs = xs

        def tolist(self):
            return list(self._xs)

    def __init__(self, vals):
        self._vals = vals

    def __len__(self):
        return len(self._vals)

    def topk(self, want):
        order = sorted(range(len(self._vals)),
                       key=lambda i: -self._vals[i])[:want]
        return (self._Row([self._vals[i] for i in order]),
                self._Row(order))


def _log_softmax_row(logits):
    """log_softmax over one logits row: exactly _next_logprobs'
    computation (float(), then log_softmax) when the row is a torch
    tensor; a numerically equivalent pure-python version when it is not
    (fake models, in environments where torch may not even import)."""
    try:
        import torch
        import torch.nn.functional as F
    except Exception:
        torch = None
    if torch is not None and isinstance(logits, torch.Tensor):
        return F.log_softmax(logits.float(), dim=-1)
    vals = logits.tolist() if hasattr(logits, "tolist") else list(logits)
    peak = max(vals)
    lse = peak + math.log(sum(math.exp(v - peak) for v in vals))
    return _LogVec([v - lse for v in vals])


def _model_input(ids, model):
    """Batch-of-one model input for `ids`: a torch tensor on the model's
    device when torch is available; the nested-list equivalent otherwise
    (only fake models ever see that path -- a real model implies torch)."""
    try:
        import torch
        return torch.tensor([ids], device=model.device)
    except Exception:
        return [list(ids)]


def _topk_pairs(lp, want):
    """The `want` best (logp, token_id) pairs of a log-prob vector.

    The request is clamped to the vector's length: a model whose logits
    row is shorter than the caller's widest ask (the mass-adaptive
    widening in _choose_token reaches 12,800) returns everything it has
    instead of raising -- callers already treat "fewer pairs than
    wanted" as "that was the whole distribution". A torch tensor's topk
    raises on an oversize k; the pure-python _LogVec tolerates it, which
    is why the stub harness never saw this."""
    vals, idx = lp.topk(min(want, len(lp)))
    return list(zip(vals.tolist(), idx.tolist()))


class _FallbackSource:
    """Distribution source over the plain _next_logprobs path: prime and
    advance each recompute the full-prefix log-probs (one _next_logprobs
    call per position), and topk reads the stored vector, so repeated
    topk calls at increasing widths cost no extra model pass. This is
    the backend whenever there is no usable cached model -- including
    the whole stub harness, where get_model yields no model at all."""

    def prime(self, ids):
        self._ids = list(ids)
        self._lp = _next_logprobs(self._ids)
        return self

    def topk(self, want):
        return _topk_pairs(self._lp, want)

    def advance(self, token_id):
        self._ids.append(token_id)
        self._lp = _next_logprobs(self._ids)


_UNPROBED = object()
_DYNAMIC_CACHE_CLS = _UNPROBED


def _dynamic_cache_cls():
    """transformers' DynamicCache class, or None where it does not exist
    (older transformers, or no transformers at all). Probed once and
    cached at module level -- the import is not repeated per call."""
    global _DYNAMIC_CACHE_CLS
    if _DYNAMIC_CACHE_CLS is _UNPROBED:
        try:
            from transformers import DynamicCache
            _DYNAMIC_CACHE_CLS = DynamicCache
        except Exception:
            _DYNAMIC_CACHE_CLS = None
    return _DYNAMIC_CACHE_CLS


def _cached_forward(model, ids, cache):
    """One KV-cached model pass: returns (cache, log-prob vector) for the
    position after `ids` -- the state's full context when `cache` is
    None (priming), a single new token against the stored cache
    otherwise. The log-probs are computed exactly as _next_logprobs
    computes them (log_softmax over the float logits).

    Prefers the transformers Cache API when available: a fresh
    DynamicCache is created at priming and the same (updated) object
    is threaded through each step, with the updated cache taken from
    the output (outputs.past_key_values, else outputs.cache, else the
    object passed in -- a Cache is updated in place, so that is the
    same cache either way). The cache is threaded as past_key_values=
    on BOTH paths: it is the stable documented kwarg, whereas the
    cache= alias's acceptance varies by transformers version -- and a
    silently ignored kwarg would run the forward against the wrong
    context, which is exactly the failure the section 19 length
    invariant exists to catch."""
    import contextlib
    try:
        import torch
        grad = torch.no_grad()
    except Exception:
        grad = contextlib.nullcontext()
    cls = _dynamic_cache_cls()
    with grad:
        if cls is not None:
            if cache is None:
                cache = cls()
            out = model(_model_input(ids, model), use_cache=True,
                        past_key_values=cache)
            new = getattr(out, "past_key_values", None)
            if new is None:
                new = getattr(out, "cache", None)
            return (cache if new is None else new), \
                _log_softmax_row(out.logits[0, -1])
        kw = {"use_cache": True}
        if cache is not None:
            kw["past_key_values"] = cache
        out = model(_model_input(ids, model), **kw)
    return out.past_key_values, _log_softmax_row(out.logits[0, -1])


def _common_prefix_len(a, b):
    """Length of the longest common prefix of two token-id sequences."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _layer_state_nonempty(value):
    """Whether a cache layer's non-KV state slot holds anything: a
    dict of tensors counts by its size, a tensor by its element
    count, anything else present-and-not-None counts as held."""
    if value is None:
        return False
    if isinstance(value, dict):
        return len(value) > 0
    numel = getattr(value, "numel", None)
    if callable(numel):
        return numel() > 0
    try:
        return len(value) > 0
    except TypeError:
        return True


def _crop_cache(cache, n):
    """Rewind `cache` to its first `n` positions, by slicing its KV
    tensors directly; returns the cache (the same object, except for
    the legacy tuple, whose sliced replacement the caller assigns).

    Cache.crop() is NEVER called: its argument changed meaning
    across transformers versions -- it once took the absolute length
    to keep and now takes a COUNT of tokens to remove, the old
    reading surviving only as a deprecated shim -- so no call to it
    can be trusted to rewind by `n`. The shapes understood, all
    sliced on the sequence dimension:

    - a legacy past_key_values tuple of per-layer (key, value)
      tensors: sliced on dim 2 into a new tuple;
    - a current Cache: a `.layers` sequence whose layers carry
      `keys` / `values` tensors -- sliced IN PLACE on dim -2.
      Layers not yet initialised (keys/values None) are skipped. A
      layer carrying non-KV state instead (conv_states /
      recurrent_states, present and non-empty) makes the whole cache
      non-rewindable and raises TypeError: that state is a function
      of every token seen, and no slicing un-runs it;
    - an old DynamicCache: `.key_cache` / `.value_cache` lists of
      tensors, sliced in place on dim 2.

    Anything else raises TypeError. The caller treats a raise as the
    verdict "this run's cache cannot rewind", not as an error to
    retry."""
    if isinstance(cache, tuple):
        return tuple((k[:, :, :n], v[:, :, :n]) for k, v in cache)
    layers = getattr(cache, "layers", None)
    if layers is not None:
        # Pre-scan before mutating anything: one layer with live
        # recurrent state vetoes the rewind for the whole cache.
        for layer in layers:
            for attr in ("conv_states", "recurrent_states"):
                if _layer_state_nonempty(getattr(layer, attr, None)):
                    raise TypeError(
                        "cache layer carries non-KV state "
                        f"({attr}); it cannot be rewound by slicing")
        for layer in layers:
            keys = getattr(layer, "keys", None)
            if keys is not None:
                layer.keys = keys[..., :n, :]
            values = getattr(layer, "values", None)
            if values is not None:
                layer.values = values[..., :n, :]
        return cache
    key_cache = getattr(cache, "key_cache", None)
    value_cache = getattr(cache, "value_cache", None)
    if key_cache is not None and value_cache is not None:
        for i in range(len(key_cache)):
            if key_cache[i] is not None:
                key_cache[i] = key_cache[i][:, :, :n]
            if value_cache[i] is not None:
                value_cache[i] = value_cache[i][:, :, :n]
        return cache
    raise TypeError(f"cannot crop a cache of type {type(cache).__name__}")


def _cache_seq_len(cache):
    """The sequence length `cache` actually represents, measured by
    introspecting the same shapes _crop_cache understands: a legacy
    tuple's first pair's key (dim 2), a layered Cache's first
    initialised layer's keys (dim -2), an old DynamicCache's first
    key_cache tensor (dim 2). None when the shape is unrecognised --
    then no length check is possible and none is enforced."""
    if isinstance(cache, tuple):
        for k, _v in cache:
            if k is not None:
                try:
                    return k.shape[2]
                except Exception:
                    return None
        return None
    layers = getattr(cache, "layers", None)
    if layers is not None:
        for layer in layers:
            keys = getattr(layer, "keys", None)
            if keys is not None:
                try:
                    return keys.shape[-2]
                except Exception:
                    return None
        return None
    key_cache = getattr(cache, "key_cache", None)
    if key_cache is not None:
        for t in key_cache:
            if t is not None:
                try:
                    return t.shape[2]
                except Exception:
                    return None
        return None
    return None


class _Cursor:
    """The run's ONE KV cache, kept as a cursor over the state tree
    (spec section 19).

    A frontier run is a walk over a tree of token contexts: every
    state extends the prompt, and sibling states share their ancestry.
    Instead of every sim priming a private cache from token zero and
    discarding it, the run keeps a single cache and MOVES it. The
    cursor records the ids its cache currently represents; move_to
    repositions it:

    - target == cursor: the stored lp is served as-is (an exact hit,
      zero model work);
    - target ahead (cursor ids are a prefix): ONE forward over the
      unshared suffix;
    - target behind or divergent: the cache is rewound by cropping
      to the longest common prefix, then the target's tail is
      forwarded in one call. An ANCESTOR target is the special case:
      rewind to len(target) - 1 and replay the single last token,
      because the lp at a position is only produced by a forward that
      ENDS there.

    A cache that cannot be cropped degrades to full re-primes on
    backward moves only (the first failed crop is remembered; later
    backward moves do not retry it) -- forward moves keep working.
    Any forward failure invalidates the cursor (it resets to empty)
    and propagates, so the sim that asked for the move falls back to
    the uncached source and the search never depends on the cursor
    working. Later sims may retry the cursor from empty.

    The cursor also VERIFIES its bookkeeping: after every move and
    advance, the cache's measured sequence length (_cache_seq_len --
    introspected from the cache's own tensors, never from a cache
    method) must equal the length of the ids the cursor claims to
    represent. A mismatch is a DESYNC: the forward did not run
    against the cache the cursor threaded (a silently ignored kwarg
    is the suspected cause), so the cache in hand describes some
    other context while the lp beside it pretends otherwise. A
    desynced move retries ONCE as a full re-prime; if that cache is
    still the wrong length the cursor invalidates and raises, as a
    forward failure does. A desynced advance invalidates and raises
    directly. Shapes _cache_seq_len cannot measure are not checked.

    The counters make the saving measurable: moves, exact hits,
    tokens forwarded by moves, tokens cropped by rewinds, full
    re-primes, desyncs, and the naive baseline -- the sum of len(ids)
    over all move targets, i.e. what priming every sim from scratch
    (the pre-section-19 behaviour) would have forwarded."""

    def __init__(self):
        self._model = None                # bound lazily, like _sim_source
        self._cache = None
        self.ids = []                     # what the cache represents
        self._lp = None                   # log-prob row at the cursor head
        self._crop_failed = False         # this run's cache can't rewind
        self.used = False                 # any move has succeeded
        self.moves = 0
        self.exact_hits = 0
        self.tokens_forwarded = 0
        self.tokens_cropped = 0
        self.reprimes = 0
        self.desyncs = 0
        self.naive_tokens = 0

    def _bind(self):
        if self._model is None:
            _, model = get_model()
            if model is None:
                raise RuntimeError("no model for the cursor to bind")
            self._model = model
        return self._model

    def _invalidate(self):
        self._cache = None
        self.ids = []
        self._lp = None

    def _desynced(self, want):
        """Whether the cache in hand measurably disagrees with the
        ids the cursor claims for it: its introspected sequence
        length is known and is not `want`. Unmeasurable shapes are
        taken on trust (False)."""
        measured = _cache_seq_len(self._cache)
        return measured is not None and measured != want

    def move_to(self, ids):
        """Reposition the cursor at `ids`; return the log-prob row for
        the position after `ids`. Raises (with the cursor reset to
        empty) if a forward fails."""
        model = self._bind()
        ids = list(ids)
        self.moves += 1
        self.naive_tokens += len(ids)
        if self._cache is not None and ids == self.ids:
            self.exact_hits += 1
            self.used = True
            return self._lp
        try:
            if self._cache is None:
                self._cache, self._lp = _cached_forward(model, ids, None)
                self.tokens_forwarded += len(ids)
            else:
                common = _common_prefix_len(self.ids, ids)
                if common == len(self.ids):
                    # Extension: forward only the unshared suffix.
                    self._cache, self._lp = _cached_forward(
                        model, ids[common:], self._cache)
                    self.tokens_forwarded += len(ids) - common
                else:
                    # Backward or divergent: rewind, then forward the
                    # target's tail. An ancestor target replays its
                    # last token (see the class docstring).
                    rewind = len(ids) - 1 if common == len(ids) else common
                    cropped = False
                    if not self._crop_failed:
                        try:
                            self._cache = _crop_cache(self._cache, rewind)
                            cropped = True
                        except Exception:
                            # Not a verdict on the run, only on this
                            # cache type: remember it and re-prime
                            # below; later backward moves skip the
                            # attempt. (A crop that half-mutated the
                            # cache before raising is harmless -- the
                            # re-prime replaces the object wholesale.)
                            self._crop_failed = True
                    if cropped:
                        self.tokens_cropped += len(self.ids) - rewind
                        self._cache, self._lp = _cached_forward(
                            model, ids[rewind:], self._cache)
                        self.tokens_forwarded += len(ids) - rewind
                    else:
                        self._cache, self._lp = _cached_forward(
                            model, ids, None)
                        self.tokens_forwarded += len(ids)
                        self.reprimes += 1
            if self._desynced(len(ids)):
                # The forwards above returned a cache whose measured
                # length is not the target's: they did not run
                # against the cache the cursor threaded, so this
                # cache describes another context. Count the desync
                # and retry ONCE as a full re-prime from nothing; if
                # that cache is still measurably the wrong length,
                # this model cannot be trusted with a cursor at all
                # -- fall through to the invalidation below.
                self.desyncs += 1
                self._cache, self._lp = _cached_forward(model, ids, None)
                self.tokens_forwarded += len(ids)
                self.reprimes += 1
                if self._desynced(len(ids)):
                    raise RuntimeError(
                        "cache length still wrong after a full "
                        "re-prime; the cursor cannot trust this model")
        except Exception:
            self._invalidate()
            raise
        self.ids = ids
        self.used = True
        return self._lp

    def advance(self, token_id):
        """Feed one token at the cursor head (a sim's chosen token);
        return the new log-prob row. On failure the cursor is
        invalidated and the error propagates, exactly as a private
        source's advance failure propagates today -- but the cursor is
        left empty rather than poisoned, so later sims start clean."""
        model = self._bind()
        try:
            self._cache, self._lp = _cached_forward(
                model, [token_id], self._cache)
        except Exception:
            self._invalidate()
            raise
        self.ids = self.ids + [token_id]
        if self._desynced(len(self.ids)):
            # The advance did not land on the threaded cache (see
            # move_to): the cursor's bookkeeping no longer describes
            # the cache in hand. There is no cheaper honest recovery
            # mid-sim -- invalidate and let the failure propagate.
            self.desyncs += 1
            self._invalidate()
            raise RuntimeError(
                "cache length wrong after an advance; the cursor "
                "cannot trust this model")
        return self._lp


class _CachedSource:
    """KV-cached distribution source: prime runs the model ONCE over the
    state's full ids and keeps the KV cache; advance feeds the single
    new token against that cache. A sim of n tokens therefore costs one
    full-length pass plus n-1 single-token passes, instead of n
    ever-longer full passes -- the O(n^2) recomputation _next_logprobs
    imposes on every sim.

    With a cursor (spec section 19) the source is a thin adapter over
    the run's shared cache instead: prime MOVES the cursor to the
    state's ids, topk reads the cursor's lp, advance feeds the token
    to the cursor -- and when the sim ends, the cursor stays wherever
    the sim finished, ready for the next sim to move from there.
    Without one, the cache is private to the sim, as before."""

    def __init__(self, model=None, cursor=None):
        self._model = model
        self._cursor = cursor
        self._cache = None
        self._lp = None

    def prime(self, ids):
        if self._cursor is not None:
            self._lp = self._cursor.move_to(ids)
            return self
        self._cache, self._lp = _cached_forward(self._model, ids, None)
        return self

    def topk(self, want):
        return _topk_pairs(self._lp, want)

    def advance(self, token_id):
        if self._cursor is not None:
            self._lp = self._cursor.advance(token_id)
        else:
            self._cache, self._lp = _cached_forward(self._model,
                                                    [token_id],
                                                    self._cache)


def _sim_source(ids, cfg=None):
    """A primed distribution source for one sim starting at `ids`.

    The KV-cached source is used when get_model() yields a real model;
    if priming it fails for any reason (a model without KV-cache
    support, no torch, an unexpected output shape) the sim falls back to
    the plain _next_logprobs path, so the search never depends on the
    cache working.

    When the run's cursor is enabled (spec section 19) the cached
    source is backed by the cursor: priming moves the shared cache to
    `ids`. A failed move has already reset the cursor, and the sim
    falls back directly -- it does not retry with a private cache,
    since the failure was the model's, not the cursor's."""
    cursor = getattr(cfg, "cursor_state", None) if cfg is not None else None
    if cursor is not None:
        try:
            return _CachedSource(cursor=cursor).prime(ids)
        except Exception:
            return _FallbackSource().prime(ids)
    _, model = get_model()
    if model is not None:
        try:
            return _CachedSource(model).prime(ids)
        except Exception:
            pass
    return _FallbackSource().prime(ids)


def _escape_estimate_letters(ids, morse, offset, cfg):
    """Escape estimate for letters mode (spec 5e): a ONE-TOKEN lookahead,
    priced as a RACE. From the state's current next-token distribution,
    sum probability mass by each token's FIRST marker outcome: scanning
    the token's surface, the first marker letter (case-insensitive)
    decides whether the token would earn a given symbol, a wrong one, or
    nothing (no marker at all -- marker-free babble). Babble neither
    helps nor harms; it only passes time. What decides whether this
    state ever earns its next symbol is therefore the race between the
    needed marker and a wrong one, and treating the per-token outcomes
    as memoryless (the one-token masses frozen, as in the terminal
    estimator) the needed marker wins that race with probability
    p_needed / (p_needed + p_wrong) -- however small p_needed is per
    token. That ratio, not the raw per-token mass, is the honest price
    in a mode where markers are rare per token but accumulate over a
    long run: the contribution for a symbol is the log of its win
    probability, floored at 1e-9 exactly as the terminal estimator
    floors its masses, and the stored next_mass IS the win probability,
    so the section 8 diagnostics quote a meaningful number instead of
    the per-token mass (~0.0000). If there is no marker mass at all the
    race is undefined and the floor convention applies (win probability
    0, contribution log 1e-9). Every lookahead symbol is priced off this
    same distribution (frozen context); later markers inside
    multi-marker tokens and everything past one token are ignored --
    the price of a cheap estimate."""
    markers = {cfg.letters[0].lower(): ".", cfg.letters[1].lower(): "-",
               cfg.letters[2].lower(): " "}
    mass = {".": 0.0, "-": 0.0, " ": 0.0}
    for v, i in _token_candidates(ids, cfg.top_k):
        if v < cfg.floor or i in cfg.banned:
            continue
        for ch in _text(i):
            sym = markers.get(ch.lower())
            if sym is not None:
                mass[sym] += math.exp(v)
                break                     # first marker outcome only
    marker_total = mass["."] + mass["-"] + mass[" "]

    def race(sym):
        """Win probability of the marker for `sym` against wrong markers."""
        p_needed = mass[sym]
        p_wrong = marker_total - p_needed
        if p_needed + p_wrong <= 0.0:
            return 0.0                    # no marker mass: floored below
        return p_needed / (p_needed + p_wrong)

    total = 0.0
    first_mass = None
    end = min(offset + cfg.lookahead, len(morse))
    for j in range(offset, end):
        win = race(morse[j])
        total += math.log(max(win, 1e-9))
        if first_mass is None:
            first_mass = win
    return total, (first_mass if first_mass is not None else 0.0)


# Natural class shares under the QWERTY-row alphabets (spec section
# 23; Brown corpus, token-weighted): terminal mode supplies dot
# .353 / gap .356 / dash .291 over word endings, second mode dot
# .401 / gap .341 / dash .258 over second letters. This table is the
# COMPROMISE between those two supplies -- the frozen price the cheap
# escape estimator puts on every lookahead symbol past the first,
# whose context (and mode-specific supply) it does not guess (spec
# section 13).
_CLASS_SHARE = {".": 0.38, " ": 0.35, "-": 0.27}


def _pending_keeps_reachable(surface, pending, needed, extractor):
    """Does this next token keep `needed` reachable for the pending
    fragment? (The cheap estimator's per-token question, spec 13.)

    A token keeps the needed symbol reachable in exactly two ways:

    - it CONTINUES the fragment (no leading space) and the resulting
      longer fragment still has the needed class among its possible
      classes -- wordlist arithmetic only, no model pass; or
    - it SEALS the fragment where it stands (a word-start token, an
      ender, bare whitespace) and the fragment as it stands is a
      gate-passing complete word whose class IS the needed symbol.

    A continuation token that itself contains the sealing whitespace
    completes the word inside the token; that word is then judged
    directly, like a seal. Everything else contributes nothing."""
    cls = _classify(surface)
    if cls is not None:
        kind, core = cls
        if kind == "cont":
            return needed in _possible_classes(pending + core, extractor)
        # "start" / "ender": the fragment is judged as it stands.
        return _word_class(pending, extractor) == needed
    if not surface.strip() or surface[0].isspace():
        # Bare whitespace, or a word-start the classifier rejects (it
        # contains further whitespace): either way the fragment seals.
        return _word_class(pending, extractor) == needed
    run = re.match(r"\S+", surface).group()
    if surface[len(run):][:1].isspace():
        word = pending + run              # completed inside this token
        return _word_class(word, extractor) == needed
    return needed in _possible_classes(pending + run, extractor)


def _escape_estimate(ids, morse, offset, pending, cfg):
    """Viability of what remains (spec 3.4): (sum of log M, first M).

    Terminal mode is the CHEAP estimator of spec section 13: exactly
    ONE distribution pass per estimate (the top --top-k next tokens at
    the state's context), and everything else is wordlist arithmetic.
    The version this replaced re-ran word_candidates() -- several
    uncached full-prefix model passes -- for every lookahead symbol of
    every deposit, and once settling multiplied the deposit rate it,
    not the sims, was the dominant cost of a real run.

    next_mass, for the chain's next symbol, is the mass of next tokens
    that keep that symbol reachable: for a lettered pending fragment,
    tokens that grow it toward a needed-class completion or seal it as
    the needed class (_pending_keeps_reachable); at a clean boundary,
    tokens whose first word-fragment can still complete to the needed
    class (its _possible_classes). A no-letter pending fragment is
    filler in progress: it constrains nothing, so the boundary rule
    prices the state. Past the first symbol, each remaining lookahead
    symbol is priced at its natural class share (_CLASS_SHARE) -- the
    context there is not guessed at all, which is cruder than the old
    frozen-context word_candidates estimate and much cheaper; the
    estimator stays deterministic (no RNG anywhere in it). At the
    chain's end the only remaining event is the sentence-ender, priced
    from the same single distribution as the mass of tokens that open
    with one."""
    if cfg.mode == "letters":
        return _escape_estimate_letters(ids, morse, offset, cfg)
    pairs = _token_candidates(ids, cfg.top_k)   # THE one distribution pass
    live = [(v, i) for v, i in pairs
            if v >= cfg.floor and i not in cfg.banned]
    if offset >= len(morse):
        mass = 0.0
        for v, i in live:
            s = _text(i).lstrip()
            if s and s[0] in ENDERS:
                mass += math.exp(v)
        return math.log(max(mass, 1e-9)), mass
    needed = morse[offset]
    mass = 0.0
    if pending and any(c.isalpha() for c in pending):
        # Section 17: a fragment settled to the needed class is
        # certain for this symbol -- every continuation keeps it
        # settled (all-pass), and sealing it earns the class -- so
        # its mass is the whole live mass, no per-token walk needed.
        _, settled, s_outcome = _fragment_annotation(pending,
                                                     cfg.extractor)
        if settled and s_outcome == needed:
            mass = sum(math.exp(v) for v, i in live)
        else:
            for v, i in live:
                if _pending_keeps_reachable(_text(i), pending, needed,
                                            cfg.extractor):
                    mass += math.exp(v)
    else:
        for v, i in live:
            m = re.search(r"\S+", _text(i))
            if m and needed in _possible_classes(m.group(), cfg.extractor):
                mass += math.exp(v)
    total = math.log(max(mass, 1e-9))
    end = min(offset + cfg.lookahead, len(morse))
    for j in range(offset + 1, end):
        total += math.log(_CLASS_SHARE[morse[j]])
    return total, mass


def _state_score(state, cfg):
    """Score of section 3.4: fluency + progress + viability - rent.

    Fluency is per-token so states of different lengths compare fairly;
    progress and escape are in log-probability-ish units, weighted by
    --alpha / --beta so the balance is a parameter, not a constant."""
    fluency = state.logp / state.ntok if state.ntok else 0.0
    return (fluency + cfg.alpha * state.offset + cfg.beta * state.escape
            - cfg.rent * state.attempts)


class _Frontier:
    """Score-ordered pool of states, with merging and the deposit prunes.

    States are keyed by their full token context: two sims arriving at the
    same context by different routes are the same state, so they merge --
    keeping the better score's fields and the union of failure memory
    (spec section 5). The heap is lazy: a merge pushes a fresh entry and
    stale entries are recognised at pop time by their score no longer
    matching the state's."""

    def __init__(self, morse, cfg):
        self.morse = morse
        self.cfg = cfg
        self.states = {}                  # key -> _FrontierState
        self.heap = []                    # (-score, tiebreak, key)
        self.tie = 0

    def __len__(self):
        return len(self.states)

    def _push(self, state):
        self.tie += 1
        heapq.heappush(self.heap, (-_state_score(state, self.cfg),
                                   self.tie, state.key()))

    def _fails_prune(self, state):
        """The deposit prune (spec 3.1): a state whose pending fragment
        carries letters and cannot complete to the chain's next symbol
        has zero escape routes; so is a state past the chain's end still
        carrying a lettered fragment (that fragment would be an extra,
        unaligned carrier), and a state whose offset is past the chain.
        A fragment with no letters is filler in progress -- it earns
        nothing and never trips the prune.

        Section 17 sharpens the fragment test with the automaton's
        settled flag: a settled fragment's outcome is already decided,
        whatever follows it. It is pruned only when the decision is a
        class the chain does not need here; a fragment settled to the
        needed class is a certain earn (its outcome set is the
        singleton, so the membership test below would keep it anyway
        -- the flag's real work is the NO-OP case: a fragment settled
        to carry nothing earns nothing and never fails, so truncating
        it would throw away a live state for no gain)."""
        m = len(self.morse)
        if state.offset > m:
            return True
        if state.pending and any(c.isalpha() for c in state.pending):
            if state.offset == m:
                return True
            outcomes, settled, s_outcome = _fragment_annotation(
                state.pending, self.cfg.extractor)
            if settled:
                return s_outcome is not None \
                    and s_outcome != self.morse[state.offset]
            if self.morse[state.offset] not in outcomes:
                return True
        return False

    def _truncate_to_shortest(self, state):
        """The pruned state's retryable form: truncate it to its own
        shortest prefix (spec 5d) and rebuild there. The pending fragment
        that trips the prune is no-progress tail -- the earned prefix
        before it is still a valid retry point, and dropping the whole
        state for the fragment's sake can empty the frontier entirely
        (observed on a real-model run: INFEASIBLE after 3 sims with the
        frontier at 0 states, long before the sim budget). The state's
        cover text is re-scored with the active mode's scorer; tokens are
        kept up to the one containing the shortest_len boundary (kept
        whole, ids are atomic -- the same token-granularity rule as
        salvage, including dropping a boundary token whose kept form
        would itself already fail). logp is prorated by token count (the
        state's aggregate cannot be itemised per token here); attempts
        and failure memory are preserved -- the truncated state is the
        same history, minus its tail. Returns None when there is nothing
        to truncate (the shortest prefix covers the whole state)."""
        cfg = self.cfg
        cover_ids = state.ids[state.base:]
        text = cfg.tok.decode(cover_ids)
        _, _, shortest = _score_text(text, self.morse, 0, cfg)
        if shortest <= 0:
            keep = 0
        else:
            keep = len(cover_ids)
            acc = 0
            for i, tid in enumerate(cover_ids):
                acc += len(_text(tid))
                if acc >= shortest:
                    keep = i + 1
                    break
        while keep > 0:
            t_text = cfg.tok.decode(cover_ids[:keep])
            t_longest, _, _ = _score_text(t_text, self.morse, 0, cfg)
            if t_longest >= len(t_text):
                break
            keep -= 1                     # boundary token born failed: drop
        if keep >= len(cover_ids):
            return None                   # nothing to truncate
        t_ids = state.ids[:state.base + keep]
        t_text = cfg.tok.decode(t_ids[state.base:])
        _, t_prog, _ = _score_text(t_text, self.morse, 0, cfg)
        n = len(cover_ids)
        t_logp = state.logp * keep / n if n else 0.0
        return _FrontierState(t_ids, state.base, offset=t_prog,
                              pending=("" if cfg.mode == "letters" else
                                       _trailing_fragment(t_text)),
                              logp=t_logp, ntok=keep,
                              excluded=state.excluded,
                              attempts=state.attempts)

    def deposit(self, state):
        """Deposit a state; return the stored state, or None if pruned.

        A state that trips the prune (see _fails_prune) is not dropped
        outright: it is first retried in truncated form
        (_truncate_to_shortest) -- the earned prefix without the
        uncompletable fragment -- and only if the truncated form is the
        state itself, or still trips the prune, is it dropped."""
        if self._fails_prune(state):
            state = self._truncate_to_shortest(state)
            if state is None or self._fails_prune(state):
                return None
        if state.escape is None:
            state.escape, state.next_mass = _escape_estimate(
                state.ids, self.morse, state.offset, state.pending, self.cfg)
        key = state.key()
        old = self.states.get(key)
        if old is not None:               # merge: better score, union memory
            if _state_score(state, self.cfg) > _state_score(old, self.cfg):
                old.logp, old.ntok = state.logp, state.ntok
                old.attempts = state.attempts
            old.excluded |= state.excluded
            old.guided = old.guided or state.guided   # a guided step spent
            old.finished = old.finished or state.finished  # or a finisher
            self._push(old)                           # step, from either
            return old                                # history, stays spent
                                                      # (sec. 13/14)
        self.states[key] = state
        self._push(state)
        if (self.cfg.frontier_max is not None
                and len(self.states) > self.cfg.frontier_max):
            self._trim()
        return state

    def _trim(self):
        """Drop the lowest-scoring states down to --frontier-max."""
        keep = sorted(self.states.values(),
                      key=lambda s: _state_score(s, self.cfg),
                      reverse=True)[:self.cfg.frontier_max]
        self.states = {s.key(): s for s in keep}
        self.heap = []
        for s in keep:
            self._push(s)

    def prune_below(self, min_offset):
        """Remove every state with offset < min_offset (the ratchet,
        spec section 12). The heap needs no rebuilding: it is lazy, and
        pop_best already skips entries whose key is no longer in the
        states dict. Returns the number of states removed."""
        doomed = [k for k, s in self.states.items()
                  if s.offset < min_offset]
        for k in doomed:
            del self.states[k]
        return len(doomed)

    def pop_best(self):
        """Remove and return the highest-scoring state, or None."""
        while self.heap:
            negscore, _, key = heapq.heappop(self.heap)
            state = self.states.get(key)
            if state is None:
                continue                  # already popped via a fresher entry
            if -negscore != _state_score(state, self.cfg):
                continue                  # stale entry, superseded by a merge
            del self.states[key]
            return state
        return None

    def restore(self, state):
        """Put back a state pop_best removed (the locality window's
        unchosen candidates, spec section 19): the state re-enters the
        pool exactly as it left it, under a fresh heap entry."""
        self.states[state.key()] = state
        self._push(state)


def _choose_token(source, kinds, excluded, cfg):
    """One mass-adaptive token choice for a sim (spec 3.3).

    Candidate pairs come from the sim's distribution source, so the
    widening loop below re-reads the SAME distribution at greater widths
    without ever re-running a model pass. Live candidates are the tokens
    of the wanted kinds (word-start / continuation / ender, as the sim's
    position requires), in descending probability, taken until their
    cumulative mass reaches --mass-cutoff -- so a step where the leader
    holds nearly all the mass has a live set of one, and a flat step has
    dozens. Excluded tokens (failure memory, on a sim's first step) and
    banned / below-floor tokens are not live. With a seed the choice is
    sampled from the live set (temperature-scaled); without one it is
    the leader. Returns (logp, token_id, kind, core) or None if nothing
    is live.

    kinds=None is the string-scored sim's mode (spec 5d): ANY token is
    live -- multi-word tokens, bare punctuation, fragments -- because the
    scorer, not the token classifier, decides what a token's text means.
    The fourth element returned is then the token's full surface, not a
    _classify core."""
    want = cfg.top_k
    while True:
        live = []
        mass = 0.0
        pairs = source.topk(want)
        for v, i in pairs:
            if v < cfg.floor or i in cfg.banned or i in excluded:
                continue
            if kinds is None:
                surface = _text(i)
                if not surface or "�" in surface:
                    continue
                live.append((v, i, None, surface))
            else:
                cls = _classify(_text(i))
                if cls is None or cls[0] not in kinds:
                    continue
                live.append((v, i, cls[0], cls[1]))
            mass += math.exp(v)
            if mass >= cfg.mass_cutoff:
                break
        if mass >= cfg.mass_cutoff or len(pairs) < want or want >= 6400:
            break
        want *= 4                         # flat distribution: look wider
    if not live:
        return None
    if cfg.rng is None:
        return live[0]
    weights = [math.exp(v / cfg.temperature) for v, _, _, _ in live]
    pick = cfg.rng.random() * sum(weights)
    for choice, w in zip(live, weights):
        pick -= w
        if pick <= 0:
            return choice
    return live[-1]


def _run_sim(state, morse, cfg):
    """Free-run one sim from `state` (spec 3.3, scored per spec 5d).

    The model follows its own distribution, one token at a time, with no
    restriction on token shape: a token may contain several words, part of
    a word, or bare punctuation. After each token the sim re-scores its
    whole accumulated cover STRING with _string_score -- words are read
    off the string, never off token boundaries -- and:

    - if the longest consistent prefix no longer covers the whole string,
      this token is the FIRST FAILING TOKEN. Salvage is deposited at the
      score's SHORTEST prefix -- the point where the last symbol was
      earned; the no-progress tail beyond it is dropped, not carried --
      truncated at token granularity: tokens up to and including the one
      containing the shortest_len boundary, kept whole (ids are atomic).
      One safeguard: if that boundary token itself contains a completed
      failing word past the boundary, keeping it would deposit a state
      whose own text already fails, so it is dropped too -- the same
      accepted token-granularity loss, one token further;
    - if the string has earned the whole chain at some prefix and the
      accumulated text ends in a sentence-ender, the sim is COMPLETE
      (terminal mode, spec section 14): lettered words between the
      completing word and the ender are trailing noise, which the
      decoder contract ignores, so a token that "fails" only past the
      chain's end does not fail the sim at all -- it keeps running,
      with the early-stop and stall terminations disarmed, until it
      lands an ender, and completion is granted only when the FULL
      text passes prefix verification (_verify_cover_prefix). A sim
      that earns the whole chain but never lands an ender does not
      complete; its settled deposits stand as usual;
    - if the consumed tokens outgrow the shortest prefix by more than
      --stall-tokens (counted in tokens past the token containing the
      shortest_len boundary), the sim has STALLED: a string can be wholly
      consistent with zero progress (a loop of "??????", all ignored), in
      which case shortest_len never advances while the text grows. It
      terminates, salvaging the shortest prefix with rent, and excluding
      the token that began the stall sequence there;
    - if the token budget runs out, the sim ends OPEN: its accumulated
      string, scored, becomes a deposited state.

    Two section 12 mechanisms ride on the same loop. SETTLING: whenever
    the scored progress passes a value this sim had not reached before,
    the verified prefix at that moment (the token prefix covering the
    current shortest_len, derived exactly as salvage derives a prefix)
    is recorded in the result's `settled` list; frontier_search deposits
    one state per record, so a sim that earns several symbols before
    dying banks every one of them, not just its final salvage. EARLY
    STOP: once the sim has advanced --settle-advance symbols past its
    origin state's offset (0 disables), it ends OPEN on the spot --
    banked progress is a good outcome, and the remaining tokens would
    mostly be spent finding the failure.
    """
    m = len(morse)
    ids = list(state.ids)
    logp, ntok = state.logp, state.ntok
    text = cfg.tok.decode(ids[state.base:])
    # Cumulative text length at each cover token (spans[i] covers
    # ids[base + i]); token-granularity truncation needs the spans.
    spans = []
    acc = 0
    for tid in ids[state.base:]:
        acc += len(_text(tid))
        spans.append(acc)
    first_pick = True
    used = 0
    # The most progress any prefix of this sim's text has earned (spec
    # section 14), the popped state's own text included: a state banked
    # at the chain's end completes with any ender-ending continuation,
    # and a sim that earned the final symbol before wandering into
    # trailing noise is judged by its best prefix, not its last score.
    _, best_progress, _ = _score_text(text, morse, 0, cfg)
    applied = []                          # (token_id, logp) this sim added
    settled = []                          # section 12: banked prefixes
    settled_upto = state.offset           # progress already the origin's
    # The sim's distribution source, primed on the state's full context.
    # Advancing is lazy -- done at the top of the loop, only when another
    # choice is actually needed -- so a sim that ends on a token never
    # pays for a model pass past its own end.
    source = _sim_source(ids, cfg)
    pending_advance = None

    def covering(shortest):
        """Count of cover tokens in the prefix covering `shortest` chars:
        tokens up to and including the one containing that boundary."""
        if shortest <= 0:
            return 0
        for i, cum in enumerate(spans):
            if cum >= shortest:
                return i + 1
        return len(spans)

    def prefix_state(shortest, excluded, attempts):
        """Build the state at the token prefix covering `shortest` chars
        of the sim's text: tokens up to and including the one containing
        that boundary, kept whole (ids are atomic). Its offset and
        pending fragment come from scoring its own string, so it is
        re-scored on its own terms (spec 5). One safeguard: if that
        boundary token itself contains a completed failing word past
        the boundary, keeping it would build a state whose own text
        already fails, so it is dropped too -- the same accepted
        token-granularity loss, one token further. The prefix's own
        logp is the origin state's aggregate, plus the itemised
        contributions of the tokens this sim applied within the kept
        prefix; if the boundary falls inside the origin state's own
        no-progress tail (keep < pre_count), its aggregate cannot be
        itemised, so it is prorated by token count -- an approximation,
        confined to that rare case. Salvage and the section 12 settled
        states are both built here; they differ only in the failure
        memory and attempts they carry."""
        keep = covering(shortest)
        while keep > 0:
            s_text = cfg.tok.decode(ids[state.base:state.base + keep])
            s_longest, _, _ = _score_text(s_text, morse, 0, cfg)
            if s_longest >= len(s_text):
                break
            keep -= 1                     # boundary token born failed: drop
        s_ids = ids[:state.base + keep]
        s_text = cfg.tok.decode(s_ids[state.base:])
        _, s_prog, _ = _score_text(s_text, morse, 0, cfg)
        pre_count = len(state.ids) - state.base
        if keep >= pre_count:
            s_logp = state.logp + sum(v for _, v in applied[:keep - pre_count])
        elif pre_count:
            s_logp = state.logp * keep / pre_count
        else:
            s_logp = 0.0
        st = _FrontierState(s_ids, state.base, offset=s_prog,
                            pending=("" if cfg.mode == "letters" else
                                     _trailing_fragment(s_text)),
                            logp=s_logp, ntok=keep, excluded=excluded,
                            attempts=attempts)
        if s_ids == state.ids:
            # The prefix IS the popped state itself (a same-context
            # salvage): its one-shot steps stay spent. The guided and
            # finisher flags are properties of the context, not of
            # the route that re-deposited it -- otherwise a failure
            # cycle that salvages back to the same ids would re-arm
            # both steps every pop (sections 13/14).
            st.guided = state.guided
            st.finished = state.finished
        return st

    def salvage(shortest, mode):
        """Build the deposit state at the shortest prefix (the shared
        derivation is prefix_state). Its failure memory is the first
        token BEYOND the kept prefix -- the first token of the
        continuation that failed from this state, which is what a retry
        must diverge from (spec 5); under shortest-prefix salvage that is
        not necessarily the token whose addition triggered the failure.
        When the kept prefix is the popped state itself, its failure
        memory is carried (plus that token) and an attempt is charged.
        mode "rented" is the stall salvage: a new prefix that
        nevertheless consumed a failed attempt, deposited with one
        attempt already against it. Any other new prefix is "fresh":
        no charge."""
        st = prefix_state(shortest, (), 0)
        keep = st.ntok
        bad_token = (ids[state.base + keep]
                     if state.base + keep < len(ids) else ids[-1])
        if st.ids == state.ids:
            st.excluded = state.excluded | {bad_token}
            st.attempts = state.attempts + 1
        elif mode == "rented":
            st.excluded = {bad_token}
            st.attempts = 1
        else:
            st.excluded = {bad_token}
            st.attempts = 0
        return st

    def open_state():
        """The sim's accumulated state, as the open outcome deposits
        it: the whole accumulated string, scored, with the origin
        state's failure memory kept only if nothing was applied."""
        _, prog, _ = _score_text(text, morse, 0, cfg)
        return _FrontierState(
            ids, state.base, offset=prog,
            pending=("" if cfg.mode == "letters" else
                     _trailing_fragment(text)),
            logp=logp, ntok=ntok,
            excluded=state.excluded if ids == state.ids else ())

    while used < cfg.sim_tokens:
        if pending_advance is not None:
            source.advance(pending_advance)
            pending_advance = None
        choice = _choose_token(source, None,
                               state.excluded if first_pick else (), cfg)
        if choice is None:
            break                         # nothing live: sim ends as-is
        first_pick = False
        used += 1
        v, tid, _, surface = choice
        ids.append(tid)
        pending_advance = tid
        logp += v
        ntok += 1
        text += surface
        spans.append(len(text))
        applied.append((tid, v))
        longest, progress, shortest = _score_text(text, morse, 0, cfg)
        if progress > best_progress:
            best_progress = progress
        if cfg.mode != "letters" and best_progress == m \
                and text.rstrip() and text.rstrip()[-1] in ENDERS \
                and _verify_cover_prefix(text, morse, cfg):
            # Trailing-noise completion (spec sections 14/16): the
            # chain was fully earned at some prefix of this sim and
            # the text has now ended with a sentence-ender; whatever
            # lettered words intervened between the completing word
            # and the ender are trailing noise, passable only if they
            # decode to padding symbols past the chain -- which is
            # exactly what the prefix verification -- the frontier's
            # own verifier, not the scorer -- has just confirmed.
            # The cover is the FULL text. If that verification fails
            # (a dirty tail: a dot or dash past the chain), do not
            # complete: fall through to the ordinary outcome handling
            # below.
            return _SimResult("complete", ids=ids, logp=logp)
        if longest < len(text):
            if cfg.mode != "letters" and best_progress == m:
                # This token "failed" only past the chain's end: an
                # extra carrier after the completing word is trailing
                # noise (spec section 14), not a failure. Keep running
                # -- the sim can still land the ender that completes
                # it (the verifier will judge the tail's cleanliness
                # there, spec section 16) -- with the early-stop and
                # stall terminations below disarmed for the same
                # reason: from here the sim's only remaining job is
                # the ender, and the token budget still bounds it.
                pass
            else:
                return _SimResult("failed", state=salvage(shortest, "same"),
                                  settled=settled)
        if progress == m and cfg.mode == "letters":
            # Letters mode completes the moment the last marker lands:
            # there is no ender postcondition, and the cover ENDS at the
            # completion point -- the completing sim's shortest prefix --
            # because any later marker would be extra data. Truncation
            # is at token granularity (ids are atomic): keep the tokens
            # covering the shortest prefix; any characters past the
            # completing marker inside the final token are filler by
            # construction (a marker there would have failed the sim
            # above), so the kept ids decode to exactly the chain.
            keep = covering(shortest)
            c_ids = ids[:state.base + keep]
            pre_count = len(state.ids) - state.base
            if keep >= pre_count:
                c_logp = state.logp + sum(
                    v for _, v in applied[:keep - pre_count])
            elif pre_count:
                c_logp = state.logp * keep / pre_count
            else:
                c_logp = 0.0
            c_text = cfg.tok.decode(c_ids[state.base:])
            if letters_chain(c_text, cfg.letters) == morse:
                return _SimResult("complete", ids=c_ids, logp=c_logp)
            return _SimResult("failed", state=salvage(shortest, "same"),
                              settled=settled)
        # (Word modes have no progress == m block here any more: the
        # trailing-noise completion check above subsumes the old strict
        # rule -- chain earned + ender + no lettered fragment + exact
        # cover_to_morse equality -- which is now one way, not the only
        # way, for that check's prefix verification to pass.)
        if progress > settled_upto:
            # Settle along the sim (spec section 12): this token carried
            # the sim to a progress high it had not reached before, so
            # bank the verified prefix at this point -- a state with no
            # failure memory and no attempts against it, since nothing
            # has failed from it yet. (A record whose prefix coincides
            # with the previous record's adds nothing; skip it.)
            st = prefix_state(shortest, (), 0)
            if not settled or settled[-1].ids != st.ids:
                settled.append(st)
            settled_upto = progress
        if cfg.settle_advance > 0 \
                and progress - state.offset >= cfg.settle_advance \
                and not (cfg.mode != "letters" and best_progress == m):
            # Early stop (spec section 12): the sim has advanced far
            # enough past its origin -- end it OPEN here, depositing
            # the accumulated state (and the settled prefixes above)
            # instead of spending the rest of its budget finding the
            # failure, stall or token limit. Disarmed once the chain
            # is fully earned (spec section 14): stopping there would
            # strand a completed chain one ender short of a cover.
            return _SimResult("open", state=open_state(), settled=settled)
        keep = covering(shortest)
        if len(spans) - keep > cfg.stall_tokens \
                and not (cfg.mode != "letters" and best_progress == m):
            return _SimResult("stalled", state=salvage(shortest, "rented"),
                              settled=settled)
    if used == 0:
        return _SimResult("noop")         # no live token at the first step
    return _SimResult("open", state=open_state(), settled=settled)


def _ellipsize(text, limit):
    """`text` capped at `limit` chars, with an ellipsis when cut."""
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _backed_off_state(state, morse, cfg, charge=True):
    """The escape route from a state pinned by its own pending fragment.

    A state whose text ends in a lettered fragment can be a trap: the
    fragment sits INSIDE the state's ids (the shortest prefix of the sim
    that built the state ended inside the token carrying the fragment,
    and salvage keeps that token whole), so failure memory -- which
    only ever excludes tokens BEYOND a kept prefix -- can never exclude
    it, and every retry seals the fragment the same wrong way. The
    parent context (without the fragment's token) was consumed by the
    pop and is never re-created, so the frontier can sit at one state
    forever. Observed on a real-model run: the state " sunny with"
    (offset 1, needing '.') failed 100 sims in a row with the frontier
    holding 1 state, because "with" seals as '-' and the model offers
    essentially no continuation that rescues it.

    The backed-off state truncates the popped state's ids to just
    before the FIRST token of the pending fragment and puts that token
    in its failure memory instead, so a retry from the parent context
    must diverge exactly where the trap was set. Attempts are charged
    (popped attempts + 1): backing off is a failed attempt from the
    parent context, and the rent keeps the escape route from
    outranking fresh progress. Offset and pending are re-derived by
    scoring the truncated text, as salvage derives them; logp is
    prorated by token count (the state's aggregate cannot be itemised
    per token -- the same approximation salvage uses for that case).
    Returns None when the state carries no lettered pending fragment;
    in letters mode pending is always "", so this never engages there.

    With charge=False the same truncation builds the state's
    CLEAN-BOUNDARY TWIN (spec section 13): no token is added to the
    failure memory and no attempt is charged, because nothing has
    failed -- the twin is deposited proactively, alongside a settled or
    open state, so the frontier always holds a version of that prefix
    which gets to choose the next word's opening freely instead of
    inheriting the fragment from a previous sim's momentum. The
    backed-off state above is the reactive, failure-charged version
    of the same truncation."""
    frag = state.pending
    if not frag or not any(c.isalpha() for c in frag):
        return None
    cover_ids = state.ids[state.base:]
    if not cover_ids:
        return None
    text = cfg.tok.decode(cover_ids)
    if not text.endswith(frag):
        return None                   # pending disagrees with the ids
    frag_start = len(text) - len(frag)
    keep = None
    acc = 0
    for i, tid in enumerate(cover_ids):
        acc += len(_text(tid))
        if acc > frag_start:
            keep = i                  # the token holding the fragment's
            break                     # first character: cut before it
    if keep is None:
        return None
    b_ids = state.ids[:state.base + keep]
    b_text = cfg.tok.decode(b_ids[state.base:])
    _, b_prog, _ = _score_text(b_text, morse, 0, cfg)
    n = len(cover_ids)
    b_logp = state.logp * keep / n if n else 0.0
    if charge:
        excluded = state.excluded | {cover_ids[keep]}
        attempts = state.attempts + 1
    else:                                 # the twin: no failure, no charge
        excluded = set(state.excluded)
        attempts = state.attempts
    return _FrontierState(b_ids, state.base, offset=b_prog,
                          pending=("" if cfg.mode == "letters" else
                                   _trailing_fragment(b_text)),
                          logp=b_logp, ntok=keep,
                          excluded=excluded,
                          attempts=attempts)


def _finisher_attempt(state, morse, cfg):
    """The finisher step (spec section 14): try to complete a
    one-symbol-left state deliberately, without running a sim.

    word_candidates(ender=True) yields only bare sentence-enders --
    that is its DFS contract, where the ender is a separate placement
    after the final word -- so no single call can return a candidate
    that both carries the last symbol and ends the sentence. A
    finishing candidate is therefore assembled exactly as the DFS
    assembles it (a final word, then an ender placement), in two
    cases:

    1. the state's own trailing fragment already carries the needed
       class under the active codec (merely unsealed): one ender
       placement seals it and ends the sentence;
    2. a ranked final word of the needed class (word_candidates with
       ender=False, the guided step's call), followed by an ender
       placement from the extended context.

    Each assembled full text is prefix-verified
    (_verify_cover_prefix); the first that verifies wins. Returns
    (ids, logp) for the finished cover, or None when no candidate
    verifies. Bounded cost: one word call plus at most
    guide_words + 1 ender calls per one-symbol-left state (an ender
    call is a single pass in practice: its heap never deepens)."""
    sym = morse[-1]
    tok = cfg.tok

    def ender_from(ids):
        cands = word_candidates(ids, lambda w: w.strip() in ENDERS, True,
                                cfg.cap, cfg.top_k, cfg.floor, cfg.banned,
                                cfg.rng, cfg.temperature, 4 * cfg.cap)
        return cands[0] if cands else None

    def verifies(ids):
        return _verify_cover_prefix(tok.decode(ids[state.base:]),
                                    morse, cfg)

    text = tok.decode(state.ids[state.base:])
    frag = _trailing_fragment(text)
    if frag and _word_class(frag, cfg.extractor) == sym:
        ender = ender_from(state.ids)
        if ender is not None:
            ids = state.ids + list(ender[0])
            if verifies(ids):
                return ids, state.logp + ender[1]
    words = word_candidates(
        state.ids, lambda w: cfg.extractor.feed(w) == sym, False,
        cfg.cap, cfg.top_k, cfg.floor, cfg.banned, cfg.rng,
        cfg.temperature, 4 * cfg.cap,
        gate=lambda w: _is_complete_word(w, cfg.extractor))
    for add_ids, lp, _word in words[:cfg.guide_words]:
        ids = state.ids + list(add_ids)
        ender = ender_from(ids)
        if ender is None:
            continue
        ids = ids + list(ender[0])
        if verifies(ids):
            return ids, state.logp + lp + ender[1]
    return None


def frontier_search(prompt, morse, cap=2, top_k=200, floor=-18.0, seed=None,
                    temperature=1.0, max_sims=200, sim_tokens=256,
                    mass_cutoff=0.95, frontier_max=None, alpha=1.0, beta=1.0,
                    rent=0.5, lookahead=3, stall_tokens=32, extractor=None,
                    mode="terminal", letters="jqz",
                    progress_every=25, progress=True,
                    settle_advance=4, ratchet_window=8,
                    guide_after=3, guide_words=3, cursor=True,
                    locality_margin=1.0):
    """Frontier search (spec sections 3-5). Pop the best state, free-run a
    sim from it, deposit whatever the sim leaves behind; the only committed
    output is a sim that completes the chain and verifies. On exhaustion,
    print the section 8 diagnostics and return not-ok.

    `morse` is the target symbol chain, produced by the codec step (here,
    morse_codec.text_to_morse in hide()); `extractor` is the spec 5b
    extractor the sims are judged by -- the morse / terminal-letter
    instance (_MorseExtractor) unless one is supplied. The search itself
    knows nothing about terminal letters.

    `mode` selects the extractor instance: "terminal" (spec 5c/5d, the
    word-based string scorer), "second" (spec section 18: the same
    word-based machinery, judged by the second-letter codec) or
    "letters" (spec 5e, the character-based letter-run scorer over the
    marker letters `letters`). The frontier mechanics -- salvage,
    failure memory, rent, stall -- are shared; only the scorer and
    the escape estimator change shape.

    Live progress (unless progress=False): a "[frontier]" line whenever a
    deposit beats the best offset so far, showing that state's cover text
    to date, and -- every `progress_every` sims (0 disables these, not
    the new-best lines) -- a heartbeat with sims run, elapsed time, max
    offset, frontier size and the best cover so far. A real-model run can
    take minutes; these lines are the difference between watching it
    work and wondering if it hung.

    Sims SAMPLE by default: with seed=None an effective seed is
    generated (and printed, progress permitting) and the sims sample
    from their live sets at `temperature`; pass an explicit seed to
    reproduce a run. Greedy choice survives only at the cfg level,
    for direct _run_sim callers that build their own cfg.

    Section 12 mechanisms: sims SETTLE as they go (every progress high
    a sim reaches is deposited as its own state, alongside its result)
    and STOP EARLY once they have advanced `settle_advance` symbols
    past their origin (0 disables the stop); and after each sim the
    RATCHET prunes every state more than `ratchet_window` symbols
    behind the best offset ever deposited (0 disables the ratchet),
    so the queue stops re-litigating the opening symbols.

    Section 13 mechanisms: the terminal escape estimate is CHEAP (one
    distribution pass per deposit, priced by wordlist arithmetic and
    natural class shares -- see _escape_estimate); every settled or
    open state carrying a lettered pending fragment also deposits its
    CLEAN-BOUNDARY TWIN (the same prefix truncated to just before the
    fragment's first token, no exclusion, no charge), so the frontier
    holds a version that chooses the next word's opening freely; and
    a state whose attempts reach `guide_after` without progress is
    GUIDED once (word modes only): one word_candidates call from
    it deposits up to `guide_words` states with a ranked candidate
    word of the needed class appended, the source re-deposited marked
    guided so it can still be simmed. A guided step counts as one sim
    for the budget and the heartbeats.

    Section 14 mechanisms: completion is PREFIX-WISE (word modes):
    a sim whose text earned the whole chain at some prefix and later
    ends with a sentence-ender completes with its FULL text, trailing
    noise and all, once the text passes _verify_cover_prefix. And a
    state popped at one symbol left is FINISHED deliberately, once:
    _finisher_attempt assembles ranked final-word + ender candidates
    and returns the first that prefix-verifies, no sim run; if none
    verifies, the state is re-deposited marked finished and a normal
    sim proceeds for that pop. A finisher attempt counts as one sim
    for the budget and the heartbeats.

    Section 16 tightens the verifier's tail: past the chain, only the
    codec's declared PADDING symbols may follow (for morse, gaps), so
    a sim whose tail carries a dot or dash does not complete at its
    ender -- it falls through to ordinary outcome handling, and the
    states that banked the full chain can be re-simmed for a fresh
    tail. The generator is never steered; passability is the
    decoder's judgement, declared on the extractor.

    Section 19 keeps ONE KV cache for the whole run, as a cursor over
    the state tree (see _Cursor): priming a sim MOVES the shared cache
    to the state's ids instead of building a private one from token
    zero, and at pop time a bounded LOCALITY WINDOW bends best-first
    among near-equals -- of the window's best states, only those
    within `locality_margin` of the best score are eligible, and the
    one closest to the cursor's current position is simmed, the rest
    go back.
    Scoring, deposits, merging, rent and the one-shot steps are
    untouched; --no-cursor restores the per-sim private caches and
    strict best-first exactly.

    Section 20 adds a live-frontier diagnostic at the infeasible
    exit: the INFEASIBLE line reports the best state EVER deposited,
    which may have been consumed long before the end, and the lines
    after it report the frontier as it stands at the exit -- its own
    best offset, whether the best-ever state's ids are still held,
    and its top states in score order, each with its attempts, the
    count of sims actually launched from its ids this run, and the
    size of its failure memory -- so a stall (the best state live,
    its sims unable to close) can be told apart from a succession
    (the best state gone, only resistant heirs left), and a held
    best state that was never simmed (starvation) from one whose
    sims ran into a wall of their own exclusions (strangling).

    Returns (text, cover, total_logp, ok), like word_search."""
    if mode not in ("terminal", "second", "letters"):
        raise ValueError(f"unknown mode {mode!r}")
    if mode == "letters":
        letters = _validate_letters(letters)
    tok, _ = get_model()
    if seed is None:
        # Sample by default (the user's call, after watching a greedy
        # run sit on one state): with no RNG the token choice is the
        # leader, so a retry from a state differs from the last attempt
        # only in its excluded first token and the search degenerates
        # into a line. A generated seed keeps the run reproducible
        # after the fact -- it is printed in exactly the form --seed
        # takes, so the run can be replayed verbatim.
        seed = random.Random().getrandbits(31)
        if progress:
            print(f"[frontier] no --seed given; sampling with seed "
                  f"{seed} (pass --seed {seed} to reproduce)", flush=True)
    cfg = _frontier_cfg(seed=seed, temperature=temperature, cap=cap,
                        top_k=top_k, floor=floor, sim_tokens=sim_tokens,
                        mass_cutoff=mass_cutoff, alpha=alpha, beta=beta,
                        rent=rent, lookahead=lookahead,
                        frontier_max=frontier_max, stall_tokens=stall_tokens,
                        settle_advance=settle_advance,
                        ratchet_window=ratchet_window,
                        guide_after=guide_after, guide_words=guide_words,
                        mode=mode, letters=letters, cursor=cursor,
                        locality_margin=locality_margin)
    cfg.tok = tok
    cfg.banned = set(tok.all_special_ids or [])
    cfg.extractor = extractor if extractor is not None else (
        _SecondExtractor() if mode == "second" else _MorseExtractor())
    start = tok(prompt, return_tensors=None)["input_ids"]
    frontier = _Frontier(morse, cfg)
    started = time.monotonic()
    # The section 8 diagnostics and the live progress lines share one
    # best-ever tracking: the best state EVER deposited -- including
    # offset-0 states such as the initial one -- ranked by offset, ties
    # broken by the section 3.4 state score. (The diagnostics used to
    # rank by (offset, escape) instead; the line still reports the best
    # state's measured escape mass, as before. And a version before
    # that tracked only states beating offset 0, so a run that never
    # earned a symbol reported a default "escape mass there 0.0000"
    # that was measured nowhere.)
    best = None
    best_offset = -1
    sims_run = 0
    # Sims launched per state, keyed by the state's token ids (spec
    # section 20): an honest count, incremented at the launch itself.
    # A stored state's `attempts` cannot serve as this count -- on a
    # merge the survivor keeps the better-scored deposit's fields, so
    # a heavily-simmed state can sit at attempts 0 -- while this dict
    # only ever grows, one per _run_sim handed that state's ids.
    sims_from = {}

    def cover_of(state):
        """The state's cover string so far: its ids after the prompt,
        pending fragment included (the state's text IS its ids)."""
        return tok.decode(state.ids[state.base:]) if state is not None else ""

    def track(state, announce=True):
        nonlocal best, best_offset
        if state is None:
            return
        if best is None or (state.offset, _state_score(state, cfg)) \
                >= (best.offset, _state_score(best, cfg)):
            best = state
        if state.offset > best_offset:
            best_offset = state.offset
            if progress and announce:
                print(f"[frontier] sim {sims_run}: new best, offset "
                      f"{state.offset} of {len(morse)}: "
                      f"\"{_ellipsize(cover_of(state), 300)}\"", flush=True)

    def heartbeat():
        if progress and progress_every > 0 \
                and sims_run % progress_every == 0:
            print(f"[frontier] sim {sims_run}: "
                  f"{time.monotonic() - started:.1f}s elapsed, max offset "
                  f"{best_offset} of {len(morse)}, frontier holds "
                  f"{len(frontier)} states, best so far: "
                  f"\"{_ellipsize(cover_of(best), 120)}\"", flush=True)

    def ratchet():
        # The ratchet (spec section 12): prune every state that has
        # fallen more than the window behind the best offset EVER
        # deposited. The best state itself is never pruned (its offset
        # is the threshold plus the window). len(frontier) -- and so
        # the heartbeat and diagnostics -- reflects the pruning.
        if cfg.ratchet_window > 0:
            frontier.prune_below(best_offset - cfg.ratchet_window)

    def pop_state():
        # The locality window (spec section 19): with the cursor
        # enabled and positioned, pop up to cfg.locality_window best
        # states and sim the one whose ids share the longest common
        # prefix with the cursor's current position -- the state the
        # shared cache can reach with the least model work. The
        # choice is restricted to states within cfg.locality_margin
        # of the batch's best score: pure nearest-first can starve a
        # branch whenever the frontier is smaller than the window,
        # so locality may only break near-ties, never overrule a
        # clear score lead. Ties keep the best-scored (it popped
        # first). The unchosen go straight back. Until the cursor
        # has a position (the first sim, or a run with no cacheable
        # model) and whenever it is disabled, this is exactly the
        # strict best-first pop it replaces.
        cur = cfg.cursor_state
        if cur is None or not cur.ids or cfg.locality_window <= 1:
            return frontier.pop_best()
        batch = []
        for _ in range(cfg.locality_window):
            st = frontier.pop_best()
            if st is None:
                break
            batch.append(st)
        if not batch:
            return None
        best_score = _state_score(batch[0], cfg)
        best_i, best_common = 0, -1
        for i, st in enumerate(batch):
            if _state_score(st, cfg) < best_score - cfg.locality_margin:
                continue                  # beyond the margin: the
                                          # window may not reach it
            c = _common_prefix_len(st.ids, cur.ids)
            if c > best_common:
                best_i, best_common = i, c
        for i, st in enumerate(batch):
            if i != best_i:
                frontier.restore(st)
        return batch[best_i]

    def cursor_report():
        # The section 19 accounting, printed once at the end of the
        # search and only when the cursor actually served a move: what
        # the moves cost, against what priming every sim from scratch
        # would have forwarded.
        cur = cfg.cursor_state
        if cur is not None and cur.used:
            print(f"[frontier] cursor: {cur.moves} moves, "
                  f"{cur.exact_hits} exact hits, "
                  f"{cur.tokens_forwarded} tokens forwarded, "
                  f"{cur.tokens_cropped} tokens cropped, "
                  f"{cur.reprimes} full re-primes, "
                  f"{cur.desyncs} desyncs "
                  f"(naive priming would have forwarded "
                  f"{cur.naive_tokens} tokens)", flush=True)

    def live_report():
        # The live-frontier diagnostic (spec section 20): the
        # INFEASIBLE line reports the best state EVER deposited, which
        # may have been consumed long before the end, so the line
        # alone cannot distinguish a search that died with its best
        # state still live (its sims could not close) from one whose
        # best state is long gone (only resistant heirs left). This
        # reports the frontier as it stands at the exit: its own best
        # offset, whether the best-ever state's ids are still held
        # (matched by token ids -- the stored state under that key
        # may be a merged descendant of several deposits), and the
        # top states in score order with their counts.
        # Read-only: it sorts a copy of the stored states and pops
        # nothing. Each top state is reported with two counts
        # `attempts` alone cannot give: SIMS, how many sims were
        # actually launched from the state's ids this run (counted
        # at the launch, keyed by ids -- a merged state's stored
        # attempts comes from whichever deposit scored better, so a
        # heavily-simmed state can show attempts 0), and EXCLUDED,
        # the size of its failure memory (which, unlike attempts,
        # unions on merge). Together they separate the two stall
        # signatures the counts were added for: sims ~0 beside a
        # best-ever state still held means the pops never reached
        # it (starvation); sims high with excluded grown large
        # means its sims ran and were progressively strangled by
        # their own failure memory.
        live = sorted(frontier.states.values(),
                      key=lambda s: _state_score(s, cfg), reverse=True)
        held = best is not None and best.key() in frontier.states
        live_best = max((s.offset for s in live), default=None)
        print(f"[frontier] live frontier: best offset "
              f"{live_best if live_best is not None else 'none'} of "
              f"{len(morse)}, best-ever state "
              f"{'still held' if held else 'gone'}", flush=True)
        for st in live[:5]:
            text = cover_of(st)
            tail = text if len(text) <= 40 else "..." + text[-40:]
            print(f"[frontier]   offset {st.offset}, attempts "
                  f"{st.attempts}, sims {sims_from.get(st.key(), 0)}, "
                  f"excluded {len(st.excluded)}, score "
                  f"{_state_score(st, cfg):.2f}: \"{tail}\"", flush=True)

    def deposit_twin(state):
        # The clean-boundary twin (spec section 13): a settled or open
        # state carrying a lettered pending fragment also deposits the
        # same prefix truncated to just before the fragment's first
        # token -- no exclusion, no charge -- so the frontier holds a
        # version of the state that chooses the next word's opening
        # freely. (In letters mode pending is always "", so
        # _backed_off_state returns None and this never engages.)
        twin = _backed_off_state(state, morse, cfg, charge=False)
        if twin is not None:
            track(frontier.deposit(twin))

    track(frontier.deposit(_FrontierState(list(start), len(start))),
          announce=False)
    for _ in range(max_sims):
        state = pop_state()
        if state is None:
            break
        sims_run += 1
        if (cfg.mode != "letters" and state.offset == len(morse) - 1
                and not state.finished):
            # The finisher step (spec section 14): one symbol left.
            # Rather than hoping a sim lands the final word and an
            # ender in the right order, assemble the ending
            # deliberately -- ranked final words and ender placements
            # from word_candidates, each prefix-verified -- and
            # return the first that verifies, no sim run. If none
            # verifies, the state is re-deposited marked finished
            # (the flag OR-s on merge, like guided) and a normal sim
            # proceeds for this same pop; the attempt has already
            # been charged as this pop's sim (sims_run above).
            found = _finisher_attempt(state, morse, cfg)
            if found is not None:
                f_ids, f_logp = found
                cursor_report()
                return (tok.decode(f_ids), tok.decode(f_ids[len(start):]),
                        f_logp, True)
            marked = _FrontierState(
                state.ids, state.base, offset=state.offset,
                pending=state.pending, frag_logp=state.frag_logp,
                frag_ntok=state.frag_ntok, logp=state.logp,
                ntok=state.ntok, excluded=state.excluded,
                attempts=state.attempts, guided=state.guided,
                finished=True)
            marked.escape, marked.next_mass = state.escape, \
                state.next_mass
            track(frontier.deposit(marked))
            state.finished = True
        if (cfg.mode != "letters" and cfg.guide_after > 0
                and not state.guided
                and state.attempts >= cfg.guide_after
                and state.offset < len(morse)):
            # A guided step (spec section 13): sims from this state
            # have failed guide_after times without the frontier
            # moving, so stop asking the model to babble and ASK it
            # directly -- one word_candidates call for the symbol the
            # chain needs here, its ranked words deposited as states.
            # The source is re-deposited marked guided (it may still
            # be simmed later; it is never guided twice). If
            # word_candidates finds nothing, fall through to a normal
            # sim for this pop. The step counts as one sim: sims_run
            # was already charged at the pop.
            sym = morse[state.offset]
            cands = word_candidates(
                state.ids, lambda w: cfg.extractor.feed(w) == sym, False,
                cfg.cap, cfg.top_k, cfg.floor, cfg.banned, cfg.rng,
                cfg.temperature, 4 * cfg.cap,
                gate=lambda w: _is_complete_word(w, cfg.extractor))
            if cands:
                marked = _FrontierState(
                    state.ids, state.base, offset=state.offset,
                    pending=state.pending, frag_logp=state.frag_logp,
                    frag_ntok=state.frag_ntok, logp=state.logp,
                    ntok=state.ntok, excluded=state.excluded,
                    attempts=state.attempts, guided=True,
                    finished=state.finished)
                marked.escape, marked.next_mass = state.escape, \
                    state.next_mass
                track(frontier.deposit(marked))
                for add_ids, lp, word in cands[:cfg.guide_words]:
                    # The offset counts the placed word OPTIMISTICALLY:
                    # the word is present in the ids but unsealed, and
                    # the scorer remains the arbiter on any continuation
                    # -- if a later token grows the word into another
                    # class, the sim judging that text fails it there
                    # and salvage rolls back to a verified prefix. The
                    # state therefore carries pending="" rather than
                    # the word: the word's symbol is already counted in
                    # the offset, so there is no fragment awaiting the
                    # NEXT symbol -- and pending=word would make the
                    # deposit prune price the word against that next
                    # symbol and truncate the placed word away (at the
                    # chain's last symbol, always). The word itself
                    # stays in the ids, where the scorer reads it.
                    gs = _FrontierState(
                        state.ids + list(add_ids), state.base,
                        offset=state.offset + 1, pending="",
                        logp=state.logp + lp,
                        ntok=state.ntok + len(add_ids),
                        attempts=0, excluded=())
                    track(frontier.deposit(gs))
                ratchet()
                heartbeat()
                continue
        # A sim launch (spec section 20): counted by the state's key
        # at the moment it is handed to _run_sim, so the live report
        # can say how often each surviving state was actually simmed.
        # The finisher and guided steps above are not sims and are
        # not counted -- a pop they consume without reaching this
        # line launches nothing.
        sims_from[state.key()] = sims_from.get(state.key(), 0) + 1
        result = _run_sim(state, morse, cfg)
        if result.kind == "complete":
            cursor_report()
            return (tok.decode(result.ids), tok.decode(result.ids[len(start):]),
                    result.logp, True)
        if result.kind == "noop":
            state.attempts += 1           # nowhere to go: charge rent, retry
            track(frontier.deposit(state))
            ratchet()
            heartbeat()
            continue
        track(frontier.deposit(result.state))
        if result.kind == "open":
            deposit_twin(result.state)
        for st in result.settled:
            # Settle along the sim (spec section 12): every progress
            # high the sim reached is a state in its own right. A
            # record that coincides with the result state (or another
            # record) merges into it via the frontier's keying.
            track(frontier.deposit(st))
            deposit_twin(st)
        if result.kind in ("failed", "stalled"):
            # Backed-off salvage: if the popped state is pinned by a
            # lettered pending fragment inside its own ids, also
            # deposit the parent context with that fragment's first
            # token excluded -- the escape route the sim's own salvage
            # (which re-deposits the pinned state) cannot provide.
            backed = _backed_off_state(state, morse, cfg)
            if backed is not None:
                track(frontier.deposit(backed))
            # The same, for the salvage itself (spec section 13): a
            # salvage can arrive ALREADY pinned -- its kept prefix ends
            # in a fragment that seals the wrong way -- and if a
            # higher-scoring state (notably its own clean-boundary
            # twin) monopolises the pops, the salvage may never be
            # popped, so waiting to back off until it is popped can
            # starve the escape forever (the twin's sims regenerate
            # the trap token, and each cycle's fresh salvage charges
            # no rent). Depositing its backed-off form now guarantees
            # the route exists; where a twin of the same ids is also
            # deposited, the two merge and the exclusion unions in.
            backed = _backed_off_state(result.state, morse, cfg)
            if backed is not None:
                track(frontier.deposit(backed))
        ratchet()
        heartbeat()
    if best is not None:
        max_off = best.offset
        mass = f"{best.next_mass:.4f}"    # measured at the best state
    else:
        max_off, mass = 0, "n/a"          # no state was ever deposited
    sym = morse[max_off] if max_off < len(morse) else "(ender)"
    print(f"[frontier] INFEASIBLE after {sims_run} sims: max offset {max_off} "
          f"of {len(morse)} (symbol {sym!r}), escape mass there {mass}, "
          f"frontier holds {len(frontier)} states")
    live_report()
    cursor_report()
    return tok.decode(list(start)), "", 0.0, False


# --------------------------------------------------------------------------- #
# CLI.
# --------------------------------------------------------------------------- #

def _with_closing_break(morse):
    """Append the closing word break to a word-mode chain (spec
    section 15): the codec's word gap -- three gap symbols, the "   "
    separator text_to_morse puts between plaintext words -- is
    appended if the chain does not already end with one.

    The message thereby closes itself. A morse letter is not closed
    until a gap follows it, so without the break, trailing-noise words
    carrying symbols could merge into the final letter and corrupt it
    (a real cover came back 'SECRET MESSAGR...' for 'SECRET MESSAGE'
    this way: the final '.' plus a noise '-' and '.' regrouped as R).
    With the break inside the chain it is an ordinary target: sims
    earn it with gap-class words (the commonest class), the finisher's
    one-symbol-left state is a gap state, and progress / INFEASIBLE
    accounting include it. Symbols after the break start a fresh
    letter, so the section 14 prefix verifier stays plain
    symbol-prefix equality. Letters mode is excluded: its chain
    symbols are letters in the text, not word classes, and its covers
    already end at the completing prefix."""
    if morse and not morse.endswith("   "):
        return morse + "   "
    return morse


def _read_preamble(path):
    """The text of a --preamble file (spec section 21), read as UTF-8
    and returned VERBATIM -- no stripping or editing; the separator
    rule in _seed_text keys on the file's own final character. A file
    the user explicitly named must never be silently ignored, so an
    unreadable file (missing, a directory, undecodable) raises a
    ValueError naming the path; main() turns it into a clean error."""
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except (OSError, UnicodeError) as e:
        raise ValueError(f"cannot read preamble file {path!r}: {e}") from e


def _seed_text(prompt, preamble=None):
    """The seed string the searches tokenise (spec section 21): the
    preamble file's text PREPENDED to the prompt, as ONE string, so
    the single tokenisation downstream sees the join exactly as a
    real tokenizer would (BPE merges across it are part of the
    conditioning). Separator rule: a non-empty preamble that does
    not end with whitespace is joined with a single "\\n"; one that
    already ends with whitespace is concatenated verbatim. An empty
    file (or no --preamble) is exactly the prompt alone."""
    if preamble is None:
        return prompt
    pre = _read_preamble(preamble)
    if not pre:
        return prompt
    if pre[-1].isspace():
        return pre + prompt
    return pre + "\n" + prompt


def hide(secret, prompt="The weather today is", floor=-18.0, top_k=200,
         budget=50_000, cap=2, seed=None, temperature=1.0, search="frontier",
         sims=200, sim_tokens=256, mass_cutoff=0.95, frontier_max=None,
         alpha=1.0, beta=1.0, rent=0.5, lookahead=3, stall_tokens=32,
         mode="terminal", letters="jqz", progress_every=25, progress=True,
         settle_advance=4, ratchet_window=8, guide_after=3, guide_words=3,
         cursor=True, locality_margin=1.0, preamble=None):
    """Encode `secret` to morse and generate cover text whose words spell it.

    One morse symbol per whitespace word (its last letter). The default
    search is the frontier search: free-running sims judged by the external
    decoder, with salvage, failure memory and rent (see frontier_search).
    --search dfs selects the older word_search instead: it fills one
    position per symbol, each from a single ranked list of candidate words
    that mixes whole words and multi-token fusions by cumulative logprob --
    so a natural fusion (a word plus a comma, say) competes fairly and a
    poor one loses to any good single word. `cap` is the longest word (in
    tokens) the DFS candidate list may reach (the frontier search uses it
    in its guided steps, spec section 13).

    `mode` is "terminal" (one symbol per word, read off its terminal
    letter), "second" (spec section 18: one symbol per word, read off
    its SECOND letter; words with fewer than two letters are filler)
    or "letters" (spec 5e: one symbol per occurrence of a rare
    marker letter anywhere in the text -- the high-relaxation instance;
    the generator may babble freely as long as it visits the markers of
    `letters`, in dot/dash/gap order, in chain order). Letters and
    second modes are frontier-only: the DFS fills one word per symbol
    by terminal letter and has no semantics for them.

    Returns (normalized_secret, morse, text, cover, logprob, ok), where `text` is
    the full sentence and `cover` is the generated continuation to reverse.
    In the word modes the returned `morse` is the extended chain, closing
    word break included (spec section 15).

    `preamble` (spec section 21) is a FILE PATH: its text is prepended
    to the prompt and the combined string is the seed both searches
    tokenise (once, as a single string -- see _seed_text). It is
    conditioning only: never scored, never fed to the extractor, and
    never part of the cover or the decode, exactly like the prompt
    itself -- the searches treat the seed ids as an opaque prefix and
    the cover is everything after them."""
    norm = normalize(secret)
    morse = text_to_morse(norm)              # 3-space word sep -> only . - and spaces
    if mode in ("terminal", "second"):
        morse = _with_closing_break(morse)   # spec 15: the message closes itself
    if not morse:
        return norm, morse, prompt, "", 0.0, False
    if mode in ("letters", "second") and search == "dfs":
        raise ValueError(f"{mode} mode requires --search frontier")
    # Spec section 21: the seed TEXT is the preamble text + prompt
    # combined (or the prompt alone); both searches tokenise it once
    # and treat the ids as an opaque prefix, so this is the entire
    # mechanism. (Named seed_text, not seed: `seed` here is the RNG
    # seed the searches sample with.)
    seed_text = _seed_text(prompt, preamble)
    if search == "dfs":
        text, cover, logp, ok = word_search(
            seed_text, morse, cap=cap, top_k=top_k, floor=floor, budget=budget,
            seed=seed, temperature=temperature)
    else:
        text, cover, logp, ok = frontier_search(
            seed_text, morse, cap=cap, top_k=top_k, floor=floor, seed=seed,
            temperature=temperature, max_sims=sims, sim_tokens=sim_tokens,
            mass_cutoff=mass_cutoff, frontier_max=frontier_max, alpha=alpha,
            beta=beta, rent=rent, lookahead=lookahead,
            stall_tokens=stall_tokens, mode=mode, letters=letters,
            progress_every=progress_every, progress=progress,
            settle_advance=settle_advance, ratchet_window=ratchet_window,
            guide_after=guide_after, guide_words=guide_words,
            cursor=cursor, locality_margin=locality_margin)
    # The returned text is the SENTENCE: the prompt stem + the cover.
    # The searches return the full decode, seed included; with a
    # preamble that seed is conditioning bulk, not part of the
    # sentence anyone means to read or publish, so it is dropped
    # here -- by string construction (prompt + cover), not by
    # stripping the decode, since a BPE merge may cross the
    # preamble/prompt join and leave no token boundary to strip at.
    # Without a preamble this is exactly what the searches returned.
    text = prompt + cover
    return norm, morse, text, cover, logp, ok


def main(argv=None):
    global MODEL_NAME, MODEL_DEVICE, MODEL_DTYPE, TRUST_REMOTE_CODE, \
        MODEL_EXPLICIT
    p = argparse.ArgumentParser(description="Hide a string in LM text via morse, then verify it decodes back.")
    p.add_argument("text", help="the string to hide (letters/digits; case & punctuation are normalized away)")
    p.add_argument("--prompt", default="The weather today is", help="seed prompt for the cover text")
    p.add_argument("--preamble", default=None, metavar="FILE", help="text file prepended to the prompt as conditioning (spec section 21): tokenised with the prompt as one seed string, never scored and never part of the cover")
    p.add_argument("--model", default=None, help="HF hub id or local model directory (or set MORSE_MODEL; default: distilgpt2, the only model that falls back to the offline tiny GPT-2 when it cannot be loaded -- a model named here fails loudly instead)")
    p.add_argument("--device", default=MODEL_DEVICE, help="cuda / mps / cpu (default: auto-detect)")
    p.add_argument("--dtype", default=MODEL_DTYPE, help="torch dtype, e.g. bfloat16 / float16 / float32 (default: auto)")
    p.add_argument("--trust-remote-code", action="store_true", default=TRUST_REMOTE_CODE, help="allow models that ship custom code")
    p.add_argument("--floor", type=float, default=-18.0, help="min per-token logprob (lower = more permissive)")
    p.add_argument("--top-k", type=int, default=200, help="candidate tokens considered per position")
    p.add_argument("--budget", type=int, default=50_000, help="max backtracking steps before giving up")
    p.add_argument("--cap", type=int, default=2, help="longest word in LM tokens the candidate list may reach")
    p.add_argument("--seed", type=int, default=None, help="seed to vary the cover text (reproducible)")
    p.add_argument("--temperature", type=float, default=1.0, help="sampling temperature for --seed (lower = milder variety)")
    p.add_argument("--count", type=int, default=1, help="produce N covers (different seeds) to choose from")
    p.add_argument("--search", choices=("frontier", "dfs"), default="frontier", help="search strategy (default: frontier; dfs is the old backtracking decoder, kept for comparison)")
    p.add_argument("--sims", type=int, default=200, help="frontier: max sims before INFEASIBLE")
    p.add_argument("--sim-tokens", type=int, default=256, help="frontier: token budget per sim")
    p.add_argument("--mass-cutoff", type=float, default=0.95, help="frontier: cumulative-mass cutoff for token choice in sims")
    p.add_argument("--frontier-max", type=int, default=None, help="frontier: cap on frontier states (default: none), dropping the lowest-scoring")
    p.add_argument("--alpha", type=float, default=1.0, help="frontier: score weight per symbol of progress")
    p.add_argument("--beta", type=float, default=1.0, help="frontier: score weight for escape mass")
    p.add_argument("--rent", type=float, default=0.5, help="frontier: score charged per failed attempt from a state")
    p.add_argument("--lookahead", type=int, default=3, help="frontier: symbols ahead the escape-mass estimator looks")
    p.add_argument("--stall-tokens", type=int, default=32, help="frontier: tokens a sim may spend without earning a symbol before it is terminated as stalled")
    p.add_argument("--settle-advance", type=int, default=4, help="frontier: a sim stops early (depositing what it has) once it has advanced this many symbols past its starting offset; 0 disables the early stop")
    p.add_argument("--ratchet-window", type=int, default=8, help="frontier: prune states more than this many symbols behind the best offset ever reached; 0 disables the ratchet")
    p.add_argument("--guide-after", type=int, default=3, help="frontier: after this many failed attempts from one state, guide it once -- one word-candidates call deposits ranked words of the needed class from it (word modes only); 0 disables guiding")
    p.add_argument("--guide-words", type=int, default=3, help="frontier: how many candidate words a guided step deposits")
    p.add_argument("--progress-every", type=int, default=25, help="frontier: print a heartbeat status line (sims, elapsed, max offset, best cover so far) every N sims; 0 disables heartbeats, new-best lines still print")
    p.add_argument("--no-progress", action="store_true", help="frontier: disable all live progress lines (new-best and heartbeat)")
    p.add_argument("--no-cursor", action="store_true", help="frontier: disable the shared KV-cache cursor (spec section 19): every sim primes a private cache from scratch and pops are strict best-first")
    p.add_argument("--mode", choices=("terminal", "second", "letters"), default="terminal", help="extractor instance: terminal = one symbol per word (its terminal letter); second = one symbol per word (its second letter; shorter words are filler); letters = high-relaxation letter-run mode, one symbol per rare marker letter anywhere in the text (frontier search only)")
    p.add_argument("--letters", type=_validate_letters, default="jqz", help="letters mode: the 3 distinct marker letters for dot, dash, gap, in that order (default: jqz)")
    args = p.parse_args(argv)
    if args.mode in ("letters", "second") and args.search == "dfs":
        p.error(f"{args.mode} mode requires --search frontier")
    if args.model is not None:
        MODEL_NAME = args.model
        MODEL_EXPLICIT = True
    MODEL_DEVICE = args.device
    MODEL_DTYPE = args.dtype
    TRUST_REMOTE_CODE = args.trust_remote_code

    norm = normalize(args.text)
    morse = text_to_morse(norm)
    if args.mode in ("terminal", "second"):
        # Spec section 15: print (and report against) the extended
        # chain hide() will actually target, closing break included.
        morse = _with_closing_break(morse)
    print(f"input       : {args.text!r}")
    print(f"normalized  : {norm!r}")
    print(f"morse       : {morse!r}")
    if not norm:
        print("\nNothing encodable in that input (need letters or digits).")
        return 1

    # One seed per variant; consecutive from --seed (or 0) so a run is reproducible.
    count = max(1, args.count)
    if count == 1:
        seeds = [args.seed]
    else:
        base = args.seed if args.seed is not None else 0
        seeds = [base + i for i in range(count)]

    rc = 0
    try:
        for n, sd in enumerate(seeds, 1):
            if count > 1:
                print(f"\n--- variant {n}/{count} (seed {sd}) ---")
            _, _, text, cover, logp, ok = hide(
                args.text, prompt=args.prompt, floor=args.floor, top_k=args.top_k,
                budget=args.budget, cap=args.cap, seed=sd,
                temperature=args.temperature, search=args.search, sims=args.sims,
                sim_tokens=args.sim_tokens, mass_cutoff=args.mass_cutoff,
                frontier_max=args.frontier_max, alpha=args.alpha, beta=args.beta,
                rent=args.rent, lookahead=args.lookahead,
                stall_tokens=args.stall_tokens, mode=args.mode,
                letters=args.letters, progress_every=args.progress_every,
                progress=not args.no_progress,
                settle_advance=args.settle_advance,
                ratchet_window=args.ratchet_window,
                guide_after=args.guide_after, guide_words=args.guide_words,
                cursor=not args.no_cursor, preamble=args.preamble)
            rc = max(rc, report(text, cover, logp, morse, norm, ok,
                                mode=args.mode, letters=args.letters,
                                search=args.search))
    except (ValueError, ModelLoadError) as e:
        # A user-facing error (e.g. an unreadable --preamble file, or an
        # explicitly requested model that could not be loaded): a clear
        # message and a nonzero exit, never a traceback.
        p.error(str(e))
    return rc


def report(text, cover, logp, morse, norm, ok, mode="terminal",
           letters="jqz", search="frontier"):
    """Print one cover and its round trip; return 0 (pass), 1 (infeasible),
    or 2 (round-trip mismatch). Verification uses the active mode's
    decoder: cover_to_morse (terminal codec) in terminal mode, the
    second-letter automaton's symbol scan in second mode, the
    marker-letter scan in letters mode.

    Word-mode covers are judged by the spec sections 14-16 contract,
    the same one the frontier's verifier uses: the cover's decoded
    symbol stream must have the (extended) chain as a prefix AND
    carry only the codec's padding symbols past it (section 16, so
    report and verifier agree -- a dirty tail fails here exactly as
    it fails _verify_cover_prefix), and the decoded text is produced
    by decoding exactly the first len(chain) symbols, so it is the
    message-length decode, not the whole-text decode (the full
    recovered stream is still printed above it as "reversed morse",
    noise and all). DFS covers take the same path: their chain now
    carries the closing break too, and an exact cover trivially
    satisfies the prefix rule. Letters mode keeps its exact checks --
    its covers end at the completing prefix and carry no noise."""
    if not ok:
        print("\nINFEASIBLE: could not spell that message with this model/prompt.")
        if search == "frontier":
            # Frontier-relevant knobs: --floor/--top-k/--cap are the DFS's
            # (they reach the frontier only via its escape estimator).
            print("Try a higher --sims, a different --seed, "
                  "or a different --prompt.")
        else:
            print("Try a lower --floor, a higher --top-k, or a higher --cap.")
        return 1

    print(f"\ncover text  : {text!r}")
    words = message_words(cover)
    print(f"logprob     : {logp:.2f}   ({len(words)} words)")

    if mode == "letters":
        recovered_morse = letters_chain(cover, letters)   # marker scan -> morse
        decoded = morse_to_text(recovered_morse)    # morse -> text
        morse_ok = recovered_morse == morse
        text_ok = decoded == norm
    else:
        if mode == "second":
            ext = _SecondExtractor()
            recovered_morse = "".join(_cover_symbols(cover, ext))
            padding = ext.padding_symbols
        else:
            recovered_morse = cover_to_morse(cover)     # OUTPUT words -> morse (drops ender)
            padding = _MorseExtractor.padding_symbols
        # Spec sections 14/15: prefix verification against the
        # extended chain, and the message-length decode. The chain
        # ends with the closing word break, so the truncated decode
        # may carry the break as a trailing space; tolerate it.
        # Spec section 16: the tail condition too -- past the chain
        # only the codec's declared padding symbols may follow (the
        # declaration is the extractor's; report asks it, exactly as
        # the frontier's verifier does, so the two agree).
        decoded = morse_to_text(recovered_morse[:len(morse)])
        morse_ok = recovered_morse[:len(morse)] == morse \
            and all(c in padding for c in recovered_morse[len(morse):])
        text_ok = decoded == norm or decoded.strip() == norm
    print(f"\nreversed morse : {recovered_morse!r}")
    print(f"decoded text   : {decoded!r}")

    print(f"\nmorse round-trips : {morse_ok}")
    print(f"text round-trips  : {text_ok}")
    if morse_ok and text_ok:
        print("\nPASS: cover text decodes back to the input.")
        return 0
    print("\nFAIL: round trip did not match.")
    return 2


if __name__ == "__main__":
    sys.exit(main())

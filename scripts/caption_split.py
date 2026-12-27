"""Split a transcript into caption cues by meaning; the length is a limit, not the rule.

Counting characters cuts phrases in half ("처음 보는 / 화면을", "a lot / of people"). Here a cue ends at a
sentence end or a pause. A run that is still too long is divided where the grammar allows it, with every cue inside
max_chars. Korean uses the kiwipiepy tagger when it is installed (pip install kiwipiepy) and word endings when not.
"""
import re

SENT_END = re.compile(r"[.?!。？！…]['\"”’)]*$")
NUM = re.compile(r"^[\d.,%$₩]+$")
HANGUL = re.compile(r"[가-힣]")

# English: a cue may start with these, and must not end with those
EN_START = set("and but or so because if that which who when where while than then to for with from in on at by about "
               "into after before until without like as".split())
EN_GLUE = set("a an the my your our their his her its this these those every each some any no of to for with from in on "
              "at by about into as and or but so because if when that which who is are was were be been am do does did "
              "don't doesn't didn't not can can't could will won't would should must may might has have had i you we "
              "they he she it i'm you're we're it's that's very just more most".split())

KO_BOUND = re.compile(r"^(것|거|게|건|걸|수|때|줄|적|뿐|만큼|대로|중|등|정도|개|명|분|번|시간|달|년|원|초|회)"
                      r"(이|가|은|는|을|를|도|만|에|의|이에요|예요|입니다|이다)?[.,?!]?$")
KO_AUX = re.compile(r"^(있|없|않|못|싶|보|봐|봤|주|줘|줬|드|돼|됐|해|했|하|버|놓|두|둬|아니|아닐|아닙)")
KO_CLAUSE = re.compile(r"(고|며|면|서|니까|는데|은데|지만|도록|려고|거나|든지|다가|자마자)$")
KO_SENT = re.compile(r"(?<![필중주수긴소개강동민])(요|죠|니다)$")    # a sentence end even without a full stop; not 필요, 소요, 개요
KO_ADNOMINAL = re.compile(r"(하는|되는|있는|없는|보는|쓰는|묻는|나는|오는|가는|주는|받는|만드는|의|한|된|할|될|운|던|온|간|본|쓴|준|"
                          r"매일|처음|다시|안|더|꼭|이|그|저|이런|그런|어떤|모든|새|첫)$")

_kiwi = None


def _tagger():
    global _kiwi
    if _kiwi is None:
        try:
            from kiwipiepy import Kiwi
            _kiwi = Kiwi()
        except ImportError:
            _kiwi = False
    return _kiwi


def _ko_tags(texts):
    """(first tag, last tag) of every word, or None without the tagger."""
    kiwi = _tagger()
    if not kiwi:
        return None
    spans, pos = [], 0
    for t in texts:
        spans.append((pos, pos + len(t)))
        pos += len(t) + 1
    out = [[] for _ in texts]
    k = 0
    for tok in kiwi.tokenize(" ".join(texts)):
        while k < len(spans) - 1 and tok.start >= spans[k][1]:
            k += 1
        if not tok.tag.startswith("S") or tok.tag in ("SN", "SL"):
            out[k].append(tok.tag)
    return [(o[0], o[-1]) if o else ("", "") for o in out]


def _ko_cost(word, nxt, tag, ntag):
    w = re.sub(r"[.,?!]+$", "", word)
    if w in ("이", "그", "저", "한", "두", "세", "네"):
        return 9
    if KO_BOUND.match(nxt) or (NUM.match(w) and not NUM.match(nxt)):
        return 9
    if tag:
        last, first = tag[1], ntag[0]
        if first in ("NNB", "VX", "VCP", "VCN", "XSV", "XSA"):
            return 9
        if last in ("ETM", "MM", "JKG", "MAG", "XPN"):
            return 8
        if last == "EC":
            return 1 if KO_CLAUSE.search(w) else 6
        if last in ("JX", "JKS", "JC", "MAJ"):
            return 2
        if last in ("JKO", "JKB", "JKC"):
            return 4
        return 6 if last.startswith("NN") and first.startswith("NN") else 5
    if KO_ADNOMINAL.search(w) or KO_AUX.match(nxt):
        return 8
    if KO_CLAUSE.search(w):
        return 1
    return 2 if re.search(r"(은|는|이|가|도)$", w) else 4


def _en_cost(word, nxt):
    w, n = (re.sub(r"[.,?!]+$", "", x).lower() for x in (word, nxt))
    if w in ("it", "you", "this", "that") and n in EN_START:
        return 2                                                    # "save it / and drop": the object ends the phrase
    if w in EN_GLUE or NUM.match(w):
        return 9
    return 3 if n == "of" else 1 if n in EN_START else 5


def _divide(run, limit, most=None):
    """Cheapest division of one run into cues of at most `limit` characters (and `most` words)."""
    texts = [w["text"] for w in run]
    tags = _ko_tags(texts) if any(HANGUL.search(t) for t in texts) else None
    n = len(run)
    cost_after = []
    for i in range(n - 1):
        pause = run[i + 1]["start"] - run[i]["end"]
        if re.search(r"[,;:，、]$", texts[i]):
            c = 0
        elif HANGUL.search(texts[i]) or HANGUL.search(texts[i + 1]):
            c = _ko_cost(texts[i], texts[i + 1], tags and tags[i], tags and tags[i + 1])
        else:
            c = _en_cost(texts[i], texts[i + 1])
        cost_after.append(max(0, c - (2 if pause >= 0.25 else 0)))
    best = [(0.0, 0)] + [(float("inf"), 0)] * n
    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            size = len(" ".join(texts[i:j]))
            if j - i > 1 and (size > limit or most and j - i > most):
                break
            short = 4.0 * max(0.0, 0.35 - size / limit) / 0.35       # no one-word orphans
            c = best[i][0] + 2 + short + (cost_after[j - 1] if j < n else 0)
            if c < best[j][0]:
                best[j] = (c, i)
    cues, j = [], n
    while j:
        i = best[j][1]
        cues.append(run[i:j])
        j = i
    return cues[::-1]


def cues_on_cut(words, pieces, max_chars, gap, max_words=None):
    """Cues on the clock of the edited film: [start, end, text, end of the piece]. pieces: (src start, src end, out start)
    in film order. A piece may be moved or used twice, so every word gets its time from the piece it is played in, and
    a cue never joins two places of the recording. A removed breath or filler (jump shorter than `gap`) does not end a cue."""
    runs, prev = [], None
    for a, b, off in pieces:
        for w in words:
            if w["start"] < a - 0.02 or w["end"] > b + 0.02:
                continue
            if prev is None or not -0.05 <= w["start"] - prev < gap:
                runs.append([])
            prev = w["end"]
            runs[-1].append({"text": w["text"], "start": off + max(0.0, w["start"] - a),
                             "end": off + min(b, w["end"]) - a, "piece_end": off + b - a})
    return [[c[0]["start"], c[-1]["end"], " ".join(w["text"] for w in c), c[-1]["piece_end"]]
            for run in runs for c in split_cues(run, max_chars, gap, max_words) if c[-1]["end"] > c[0]["start"]]


def split_cues(words, max_chars, gap, max_words=None):
    """words: [{'text','start','end'}, ...] on one clock. Returns a list of word lists, one per cue."""
    cues, run = [], []
    for i, w in enumerate(words):
        run.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        if nxt is None or SENT_END.search(w["text"]) or KO_SENT.search(w["text"]) or nxt["start"] - w["end"] >= gap:
            cues += _divide(run, max_chars, max_words)
            run = []
    return cues

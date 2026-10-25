"""Plan cuts that tighten speech: pauses (from audio + transcript) and fumbles (from the word list).

Pure logic, no ffmpeg: tighten.py feeds it Whisper words and silencedetect intervals, and renders
the result. Everything is in seconds on the ORIGINAL video's timeline.

A word is {"w": text as spoken (may carry punctuation), "start", "end", "p": probability}.
A cut is {"start", "end", "type", "confidence", "text", "words": [i, j)} where words is the span of
removed word indices (j exclusive), or None for pauses and hand-made cuts.
"""

from __future__ import annotations

import re
from bisect import bisect_right

TYPES = ("pause", "repeat", "false_start", "self_correction", "filler", "stutter", "manual")
# When cuts merge, the more specific reason names the result.
PRIORITY = {"self_correction": 6, "false_start": 5, "repeat": 4, "stutter": 3, "filler": 2, "manual": 1, "pause": 0}
MERGE_GAP = 0.25

SENSITIVITY = {
    #           pause/punctuation break   repeat window  longest broken-off fragment  keep cuts at or above
    "low":    {"break_gap": 0.5, "repeat_window": 2.5, "max_fragment": 3, "min_confidence": 0.75, "filler_gap": 0.4},
    "normal": {"break_gap": 0.3, "repeat_window": 4.0, "max_fragment": 5, "min_confidence": 0.6, "filler_gap": 0.25},
    "high":   {"break_gap": 0.2, "repeat_window": 6.0, "max_fragment": 7, "min_confidence": 0.45, "filler_gap": 0.15},
}

FILLERS = {"um", "umm", "ummm", "uhm", "uh", "uhh", "uhhh", "erm", "er", "err", "hmm", "hm", "hmmm", "mm", "mmm",
           "ah", "eh", "ehm"}
# Only fillers when they stand alone between pauses ("..., like, ..."), never mid-sentence.
CONTEXT_FILLERS = (("you", "know"), ("like",), ("so",))
FUNCTION_WORDS = {"i", "a", "an", "the", "and", "but", "or", "so", "to", "of", "in", "on", "at", "it", "is", "we",
                  "you", "he", "she", "they", "that", "this", "my", "our", "your", "if", "for", "with", "be", "was",
                  "are", "do", "just", "um", "uh"}
# (tokens, confidence, needs a pause/comma before it to count)
CORRECTION_MARKERS = (
    (("let", "me", "say", "that", "again"), 0.9, False),
    (("let", "me", "start", "again"), 0.9, False),
    (("let", "me", "start", "over"), 0.9, False),
    (("let", "me", "try", "that", "again"), 0.9, False),
    (("let", "me", "try", "again"), 0.85, False),
    (("let", "me", "rephrase"), 0.9, False),
    (("let", "me", "rephrase", "that"), 0.9, False),
    (("scratch", "that"), 0.9, False),
    (("no", "wait"), 0.85, False),
    (("actually", "no"), 0.75, True),
    (("or", "rather"), 0.65, True),
    (("sorry",), 0.65, True),
    (("i", "mean"), 0.6, True),
    (("wait",), 0.55, True),
)
SENTENCE_END = re.compile(r"[.?!…]$")
CLAUSE_END = re.compile(r"[,;:—–-]$")
DISFLUENCY_PROMPT = ("Umm, let me think, uh, like, you know, so, hmm... I mean, so this is, so this is the, "
                     "the the thing. Uh, sorry, let me say that again.")


def norm(word: str) -> str:
    """Lowercase, no surrounding punctuation; keeps a trailing hyphen ("th-") and inner apostrophes."""
    w = word.strip().lower()
    hyphen = w.endswith("-") and len(w) > 1
    w = re.sub(r"^[^\w']+|[^\w']+$", "", w)
    return w + "-" if hyphen and w else w


# ---- fumble detection over the word list --------------------------------------------


class _Words:
    def __init__(self, words: list[dict], cfg: dict):
        self.words, self.cfg = words, cfg
        self.n = [norm(w["w"]) for w in words]

    def __len__(self):
        return len(self.words)

    def gap_before(self, i: int) -> float:
        return float("inf") if i <= 0 else self.words[i]["start"] - self.words[i - 1]["end"]

    def gap_after(self, i: int) -> float:
        return float("inf") if i >= len(self.words) - 1 else self.words[i + 1]["start"] - self.words[i]["end"]

    def break_before(self, i: int) -> bool:
        """A pause, punctuation or a filler separates word i from the one before it."""
        if i <= 0:
            return True
        prev = self.words[i - 1]["w"].strip()
        return (self.gap_before(i) >= self.cfg["break_gap"] or bool(SENTENCE_END.search(prev))
                or bool(CLAUSE_END.search(prev)) or self.n[i - 1] in FILLERS)

    def sentence_end(self, i: int) -> bool:
        return bool(SENTENCE_END.search(self.words[i]["w"].strip()))


def _fumble(kind: str, i: int, j: int, confidence: float, reason: str) -> dict:
    return {"type": kind, "words": [i, j], "confidence": round(min(1.0, confidence), 2), "reason": reason}


def find_stutters(ws: _Words) -> list[dict]:
    out, i = [], 0
    while i < len(ws) - 1:
        w = ws.n[i]
        if w.endswith("-") and len(w) > 1 and ws.n[i + 1].startswith(w[:-1]) and ws.gap_after(i) < 0.8:
            out.append(_fumble("stutter", i, i + 1, 0.8, f"cut-off '{ws.words[i]['w']}' before '{ws.words[i + 1]['w']}'"))
            i += 1
            continue
        k = i
        while k + 1 < len(ws) and ws.n[k + 1] == w and w and ws.gap_after(k) < 0.6:
            k += 1
        if k > i:
            # "the the", "I I I": keep the last one. Repeated content words are often emphasis ("very very").
            conf = 0.85 if (w in FUNCTION_WORDS or len(w) <= 2) else 0.55
            out.append(_fumble("stutter", i, k, conf, f"'{w}' said {k - i + 1} times in a row"))
            i = k
        i += 1
    return out


def find_repeats(ws: _Words) -> list[dict]:
    """The same 2-6 word sequence said again (optionally with a filler or one word between): keep the last take."""
    out, covered = [], set()
    window = ws.cfg["repeat_window"]
    for n in range(6, 1, -1):
        for i in range(len(ws) - 2 * n + 1):
            if i in covered:
                continue
            seq = ws.n[i:i + n]
            if not all(seq):
                continue
            for between in range(0, 3):
                j = i + n + between
                if ws.n[j:j + n] != seq or ws.words[j]["start"] - ws.words[i]["start"] > window:
                    continue
                middle = ws.n[i + n:j]
                if middle and not all(m in FILLERS or m.endswith("-") for m in middle):
                    continue
                if any(ws.sentence_end(k) for k in range(i, i + n)):
                    continue  # "...to the market. The market has..." is two sentences, not a fumble
                conf = 0.6 + 0.08 * n + (0.05 if middle and all(m in FILLERS for m in middle) else 0)
                out.append(_fumble("repeat", i, j, conf, f"'{' '.join(ws.words[k]['w'] for k in range(i, i + n))}' "
                                                         "said twice; the second take is kept"))
                covered.update(range(i, j))
                break
    return out


def find_false_starts(ws: _Words) -> list[dict]:
    """A phrase broken off (pause, comma, filler) and restarted with the same first word: cut the broken part."""
    out = []
    for i in range(len(ws) - 1):
        w = ws.n[i]
        if not w:
            continue
        if w.endswith("-") and not ws.n[i + 1].startswith(w[:-1]) and ws.gap_after(i) >= ws.cfg["break_gap"]:
            s = i  # the cut-off word takes the rest of its broken phrase with it: "I wan- | we should..."
            while s > 0 and i - s < ws.cfg["max_fragment"] and not ws.break_before(s):
                s -= 1
            out.append(_fumble("false_start", s, i + 1, 0.7,
                               f"broke off '{' '.join(x['w'] for x in ws.words[s:i + 1])}'"))
            continue
        for j in range(i + 1, min(len(ws), i + ws.cfg["max_fragment"] + 1)):
            if ws.n[j] != w or ws.words[j]["start"] - ws.words[i]["start"] > ws.cfg["repeat_window"]:
                continue
            if any(ws.sentence_end(k) for k in range(i, j)):
                break  # the first phrase was a finished sentence: "We ate. We left." is fine
            if not ws.break_before(j):
                continue
            fragment = [x for x in ws.n[i:j] if x not in FILLERS]
            if ws.n[j:j + len(fragment)] == fragment:
                break  # an exact repeat (fillers aside); find_repeats handles it
            conf = 0.62 + (0.1 if ws.n[j - 1] in FILLERS or ws.gap_before(j) >= 0.5 else 0) \
                + (0.05 if CLAUSE_END.search(ws.words[j - 1]["w"].strip()) else 0)
            out.append(_fumble("false_start", i, j, conf,
                               f"broke off '{' '.join(x['w'] for x in ws.words[i:j])}' and restarted"))
            break
    return out


def find_self_corrections(ws: _Words) -> list[dict]:
    """'sorry', 'no wait', 'let me say that again'...: cut the corrected phrase plus the marker(s)."""
    out, k = [], 0
    while k < len(ws):
        hit = None
        for tokens, conf, needs_break in CORRECTION_MARKERS:
            m = len(tokens)
            if tuple(ws.n[k:k + m]) == tokens and (not needs_break or ws.break_before(k)):
                hit = (m, conf)
                break
        if not hit:
            k += 1
            continue
        end, conf = k + hit[0], hit[1]
        # Absorb chained markers and fillers: "sorry, no wait, let me say that again".
        progressed = True
        while progressed and end < len(ws):
            progressed = False
            if ws.n[end] in FILLERS:
                end += 1
                progressed = True
                continue
            for tokens, c2, _ in CORRECTION_MARKERS:
                if tuple(ws.n[end:end + len(tokens)]) == tokens:
                    end, conf, progressed = end + len(tokens), max(conf, c2), True
                    break
        # The phrase being corrected runs back from the marker to the previous break (max 12 words).
        s = k
        while s > 0 and k - s < 12:
            s -= 1
            if ws.break_before(s):
                break
        if s < k:
            out.append(_fumble("self_correction", s, end, conf,
                               f"corrected with '{' '.join(x['w'] for x in ws.words[k:end])}'"))
        k = end
    return out


def find_fillers(ws: _Words) -> list[dict]:
    out, i, gap = [], 0, ws.cfg["filler_gap"]
    while i < len(ws):
        if ws.n[i] in FILLERS:
            out.append(_fumble("filler", i, i + 1, 0.9, f"filler '{ws.words[i]['w']}'"))
            i += 1
            continue
        for tokens in CONTEXT_FILLERS:
            m = len(tokens)
            if tuple(ws.n[i:i + m]) != tokens:
                continue
            # Standalone: a pause (or another filler) on both sides of the phrase.
            left = ws.gap_before(i) >= gap or (i > 0 and ws.n[i - 1] in FILLERS)
            right = ws.gap_after(i + m - 1) >= gap or (i + m < len(ws) and ws.n[i + m] in FILLERS)
            if left and right:
                out.append(_fumble("filler", i, i + m, 0.75, f"'{' '.join(tokens)}' standing alone between pauses"))
            break
        i += 1
    return out


def find_fumbles(words: list[dict], sensitivity: str = "normal", remove_fillers: bool = True) -> list[dict]:
    """Fumble candidates as word spans, filtered by the sensitivity's minimum confidence."""
    if sensitivity not in SENSITIVITY:
        raise ValueError(f"fumble_sensitivity must be one of {', '.join(SENSITIVITY)}")
    cfg = SENSITIVITY[sensitivity]
    ws = _Words(words, cfg)
    found = find_stutters(ws) + find_repeats(ws) + find_false_starts(ws) + find_self_corrections(ws)
    if remove_fillers:
        found += find_fillers(ws)
    found = [f for f in found if f["confidence"] >= cfg["min_confidence"]]
    # One label per stretch of words: drop candidates inside a stronger (more specific) one.
    kept: list[dict] = []
    for f in sorted(found, key=lambda f: (-PRIORITY[f["type"]], -f["confidence"], f["words"][0])):
        i, j = f["words"]
        if not any(k["words"][0] <= i and j <= k["words"][1] for k in kept):
            kept.append(f)
    return sorted(kept, key=lambda f: (f["words"][0], f["words"][1]))


# ---- word timing cleanup ---------------------------------------------------------------------


def align_words_to_silence(words: list[dict], silences: list[tuple[float, float]], tail: float = 0.05) -> list[dict]:
    """Trust the audio over Whisper's word edges.

    Without VAD, Whisper often stretches the last word of a sentence across the silence after it
    ("up." lasting 1.6 s). A word that runs into measured silence is clipped to the silence start
    (plus a short tail); one that starts early inside silence is moved to the silence end. Words lying
    entirely inside a silence are left alone (pause_cuts treats low-confidence ones as noise).
    """
    out = []
    for w in words:
        start, end = w["start"], w["end"]
        for s, e in silences:
            if start < s < end and end - s >= 0.1:
                end = max(start + tail, s + tail)
            if start < e < end and e - start >= 0.1 and s <= start:
                start = min(end - tail, e - tail)
        out.append({**w, "start": round(start, 3), "end": round(end, 3)})
    return out


# ---- turning spans and silences into cuts -------------------------------------------------


def _kept_on_each_side(keep_padding: float, max_kept_pause: float) -> float:
    """Silence kept on each side of a cut: at least the padding, and half of the shortened pause."""
    return max(keep_padding, max_kept_pause / 2)


def fumble_cut(words: list[dict], span: dict, window: tuple[float, float], keep_padding: float,
               max_kept_pause: float) -> dict:
    """Cut that removes words [i, j) and most of the silence around them, never touching kept words."""
    i, j = span["words"]
    side = _kept_on_each_side(keep_padding, max_kept_pause)
    left_edge = words[i - 1]["end"] if i > 0 else window[0]
    right_edge = words[j]["start"] if j < len(words) else window[1]
    start = left_edge + min(side, max(0.0, words[i]["start"] - left_edge))
    end = right_edge - min(side, max(0.0, right_edge - words[j - 1]["end"]))
    return {"start": start, "end": max(start, end), "type": span["type"], "confidence": span["confidence"],
            "words": [i, j], "reason": span["reason"]}


def pause_cuts(words: list[dict], silences: list[tuple[float, float]], window: tuple[float, float],
               min_pause: float, keep_padding: float, max_kept_pause: float) -> list[dict]:
    """Pauses where the audio is silent AND the transcript has no words (or the audio is clearly silent).

    A transcript gap over non-silent audio (music, breathing, room noise) is not cut.
    """
    side = _kept_on_each_side(keep_padding, max_kept_pause)
    starts = [w["start"] for w in words]
    cuts = []
    for s, e in silences:
        s, e = max(s, window[0]), min(e, window[1])
        if e - s < min_pause:
            continue
        inside = [w for w in words if w["start"] < e - 0.05 and w["end"] > s + 0.05]
        if inside and all(w.get("p", 1) < 0.4 for w in inside) and e - s >= max(1.0, 2 * min_pause):
            spans, conf = [(s, e)], 0.7  # audio is clearly silent; low-confidence words are likely hallucinated
        else:
            # Sub-gaps of the silence not covered by words: both sources agree there.
            spans, cursor, conf = [], s, (0.9 if not inside else 0.8)
            for w in sorted(inside, key=lambda w: w["start"]):
                if w["start"] - cursor >= min_pause:
                    spans.append((cursor, w["start"]))
                cursor = max(cursor, w["end"])
            if e - cursor >= min_pause:
                spans.append((cursor, e))
        for a, b in spans:
            # Never start before the previous word ends or end after the next one begins.
            k = bisect_right(starts, a + 1e-6)
            prev_end = max([w["end"] for w in words[:k] if w["end"] <= b] or [window[0]])
            next_start = min([w["start"] for w in words[k:] if w["start"] >= a] or [window[1]])
            lo, hi = max(a, prev_end), min(b, next_start)
            if hi - lo < min_pause:
                continue
            start, end = lo + side, hi - side
            if end - start >= 0.1:
                cuts.append({"start": start, "end": end, "type": "pause", "confidence": conf, "words": None,
                             "reason": f"{hi - lo:.2f}s pause shortened to {max_kept_pause:.2f}s"})
    return cuts


def removed_word_indices(cuts: list[dict]) -> set[int]:
    out: set[int] = set()
    for c in cuts:
        for part in c.get("parts", [c]):
            if part.get("words"):
                out.update(range(*part["words"]))
    return out


def merge_cuts(cuts: list[dict], words: list[dict], gap: float = MERGE_GAP) -> list[dict]:
    """Join overlapping cuts, and cuts closer than `gap` unless a kept word sits between them."""
    removed = removed_word_indices(cuts)
    kept = [w for k, w in enumerate(words) if k not in removed]
    merged: list[dict] = []
    for c in sorted(cuts, key=lambda c: (c["start"], c["end"])):
        if merged:
            last = merged[-1]
            between = c["start"] - last["end"]
            word_between = any(w["start"] < c["start"] and w["end"] > last["end"] for w in kept)
            if between <= 0 or (between < gap and not word_between):
                parts = last.get("parts", [last]) + c.get("parts", [c])
                best = max(parts, key=lambda p: (PRIORITY[p["type"]], p["confidence"]))
                fumbles = [p for p in parts if p["type"] != "pause"]
                merged[-1] = {"start": last["start"], "end": max(last["end"], c["end"]), "type": best["type"],
                              "confidence": max(p["confidence"] for p in (fumbles or parts)),
                              "words": None, "reason": "; ".join(dict.fromkeys(p.get("reason", p["type"])
                                                                              for p in parts)),
                              "parts": parts}
                continue
        merged.append(c)
    return merged


def snap_cuts(cuts: list[dict], words: list[dict], fps: float, window: tuple[float, float]) -> list[dict]:
    """Snap edges to frame boundaries and make sure no kept word is cut into (shrink or split the cut)."""
    removed = removed_word_indices(cuts)
    kept = [w for k, w in enumerate(words) if k not in removed]
    frame = 1.0 / fps
    out = []
    for c in cuts:
        pieces = [(max(c["start"], window[0]), min(c["end"], window[1]))]
        for w in kept:
            nxt = []
            for a, b in pieces:
                if w["end"] <= a or w["start"] >= b:
                    nxt.append((a, b))
                    continue
                if w["start"] > a:
                    nxt.append((a, w["start"]))
                if w["end"] < b:
                    nxt.append((w["end"], b))
            pieces = nxt
        for a, b in pieces:
            # Nearest frame edge (so no sliver of a removed word survives), but inward wherever rounding
            # outward would reach into a kept word.
            fa, fb = round(a * fps) / fps, round(b * fps) / fps
            if any(w["start"] < a and w["end"] > fa for w in kept):
                fa = _ceil_frame(a, fps)
            if any(w["end"] > b and w["start"] < fb for w in kept):
                fb = _floor_frame(b, fps)
            fa, fb = max(fa, _ceil_frame(window[0], fps)), min(fb, _floor_frame(window[1], fps))
            if fb - fa >= 2 * frame - 1e-9:
                out.append({**c, "start": fa, "end": fb})
    return out


def _ceil_frame(t: float, fps: float) -> float:
    return -(-round(t * fps, 6) // 1) / fps


def _floor_frame(t: float, fps: float) -> float:
    return (round(t * fps, 6) // 1) / fps


def snap_to_words(start: float, end: float, words: list[dict]) -> tuple[float, float]:
    """Move hand-made cut edges that fall inside a word to that word's nearest boundary.

    If that would leave nothing (a short cut lying inside one word), grow it to cover the word instead:
    someone asking for a cut wants something removed.
    """
    near_s, near_e, out_s, out_e = start, end, start, end
    for w in words:
        if w["start"] < start < w["end"]:
            near_s = w["start"] if start - w["start"] < w["end"] - start else w["end"]
            out_s = w["start"]
        if w["start"] < end < w["end"]:
            near_e = w["start"] if end - w["start"] < w["end"] - end else w["end"]
            out_e = w["end"]
    if near_e - near_s > 1e-6:
        return near_s, near_e
    return out_s, out_e


def describe(cuts: list[dict], words: list[dict], context: int = 6) -> list[dict]:
    """Final cut list: ids, removed text and context, in time order."""
    removed = removed_word_indices(cuts)
    out = []
    for n, c in enumerate(sorted(cuts, key=lambda c: c["start"]), 1):
        inside = [k for k, w in enumerate(words) if k in removed
                  and min(c["end"], w["end"]) - max(c["start"], w["start"]) >= 0.5 * (w["end"] - w["start"])]
        before = [w["w"] for w in words if w["end"] <= c["start"] + 0.02][-context:]
        after = [w["w"] for w in words if w["start"] >= c["end"] - 0.02][:context]
        item = {
            "id": f"c{n}",
            "start": round(c["start"], 4),
            "end": round(c["end"], 4),
            "duration": round(c["end"] - c["start"], 4),
            "type": c["type"],
            "confidence": round(c["confidence"], 2),
            "text": " ".join(words[k]["w"] for k in inside),
            "context_before": " ".join(before),
            "context_after": " ".join(after),
            "reason": c["reason"],
        }
        if "parts" in c:
            item["merged_types"] = sorted({p["type"] for p in c["parts"]}, key=lambda t: -PRIORITY[t])
        out.append(item)
    return out


def plan_cuts(words: list[dict], silences: list[tuple[float, float]], *, fps: float, window: tuple[float, float],
              min_pause: float = 0.6, keep_padding: float = 0.15, max_kept_pause: float = 0.35,
              detect_fumbles: bool = True, sensitivity: str = "normal", remove_fillers: bool = True) -> list[dict]:
    """Pauses + fumbles -> merged, word-safe, frame-snapped cuts with ids and context."""
    cuts = pause_cuts(words, silences, window, min_pause, keep_padding, max_kept_pause)
    if detect_fumbles or remove_fillers:
        spans = find_fumbles(words, sensitivity, remove_fillers)
        if not detect_fumbles:
            spans = [s for s in spans if s["type"] == "filler"]
        cuts += [fumble_cut(words, s, window, keep_padding, max_kept_pause) for s in spans]
    return describe(snap_cuts(merge_cuts(cuts, words), words, fps, window), words) if cuts else []


# ---- timelines --------------------------------------------------------------------------


def keep_segments(cuts: list[dict], duration: float) -> list[tuple[float, float]]:
    """The parts of [0, duration] that survive the cuts."""
    segments, cursor = [], 0.0
    for c in sorted(cuts, key=lambda c: c["start"]):
        if c["start"] > cursor + 1e-6:
            segments.append((cursor, c["start"]))
        cursor = max(cursor, c["end"])
    if duration > cursor + 1e-6:
        segments.append((cursor, duration))
    return segments


def time_map(segments: list[tuple[float, float]]) -> list[dict]:
    """Original-timeline segments with their place on the new timeline."""
    out, t = [], 0.0
    for a, b in segments:
        out.append({"original_start": round(a, 3), "original_end": round(b, 3),
                    "new_start": round(t, 3), "new_end": round(t + b - a, 3)})
        t += b - a
    return out


def to_new_time(t: float, segments: list[tuple[float, float]]) -> float:
    """Original time -> new time. A time inside a cut maps to the point where the cut was joined."""
    new = 0.0
    for a, b in segments:
        if t < a:
            return new
        if t <= b:
            return new + (t - a)
        new += b - a
    return new


def srt_entries(words: list[dict], segments: list[tuple[float, float]], *, max_words: int = 7,
                max_seconds: float = 3.5) -> list[dict]:
    """Captions on the NEW timeline from the words that survived (each word must be mostly kept)."""
    def kept(w):
        overlap = sum(max(0.0, min(b, w["end"]) - max(a, w["start"])) for a, b in segments)
        return overlap >= 0.5 * max(1e-6, w["end"] - w["start"])

    entries, current = [], []
    for w in words:
        if not kept(w):
            continue
        nw = {"w": w["w"], "start": to_new_time(w["start"], segments), "end": to_new_time(w["end"], segments)}
        if current and (len(current) >= max_words or nw["end"] - current[0]["start"] > max_seconds
                        or nw["start"] - current[-1]["end"] > 0.6 or SENTENCE_END.search(current[-1]["w"].strip())):
            entries.append(current)
            current = []
        current.append(nw)
    if current:
        entries.append(current)
    return [{"start": e[0]["start"], "end": e[-1]["end"], "text": " ".join(x["w"].strip() for x in e)}
            for e in entries]

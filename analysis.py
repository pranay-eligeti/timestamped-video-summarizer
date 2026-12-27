"""Turn parsed cues into the report shown by the CLI, UI and evaluation."""
from collections import Counter
import math
import re
import time

import llm
import summarizer as s
import youtube

TOPIC_STOP = s.STOP | set(
    "about actually after again all also am any back because before being can "
    "cannot could did do does doing done down even every first get gets getting "
    "go going good got here how if into just know last let like little look lot "
    "make many maybe me more most much my next no not now off ok okay one only "
    "other out over own really right same say see should some something still "
    "take than thank thanks then thing things think those three through time "
    "today too two up us use very want way well were where why would yeah yes "
    "second sure mean kind put tell went made new week each four five six seven "
    "eight nine ten eleven twelve twenty thirty forty fifty sixty seventy eighty "
    "ninety hundred thousand million percent milliseconds seconds minutes".split())


def tokens(text):
    found = re.findall(r"[a-z0-9]+(?:['-][a-z0-9]+)*", text.casefold())
    return [w[:-2] if w.endswith("'s") else w for w in found]


def usable(word):
    return (word not in TOPIC_STOP and len(word) > 2 and not word.isdigit()
            and "'" not in word)


def extract_topics(segments, limit=6):
    """Frequent content words and two-word phrases, with their first mention."""
    count, seen_in, first = Counter(), Counter(), {}
    for index, cue in enumerate(segments):
        words = tokens(cue.text)
        grams = [w for w in words if usable(w)]
        grams += [f"{a} {b}" for a, b in zip(words, words[1:])
                  if usable(a) and usable(b)]
        count.update(grams)
        seen_in.update(set(grams))
        for gram in grams:
            first.setdefault(gram, index)
    total = len(segments)
    scores = {g: n * math.log(1 + total / seen_in[g]) * (2 if " " in g else 1)
              for g, n in count.items() if n >= 2}
    chosen = []
    for gram in sorted(scores, key=lambda g: (-scores[g], first[g], g)):
        if any(set(gram.split()) & set(other.split()) for other in chosen):
            continue
        chosen.append(gram)
        if len(chosen) == limit:
            break
    return [{"topic": g, "mentions": count[g],
             "first_mention": s.stamp(segments[first[g]].start_ms),
             "start_ms": segments[first[g]].start_ms} for g in chosen]


def _link(vid, start_ms):
    return youtube.timestamp_link(vid, start_ms) if vid and start_ms is not None else None


def _timing(cues):
    return "source timestamps" if cues[0].start_ms is not None else "unavailable"


def _word_count(texts):
    return sum(len(t.split()) for t in texts)


def analyze_extractive(cues, limit=8, vid=None):
    started = time.perf_counter()
    segments = s.merge_sentences(cues)
    # Skip very short remarks when there is enough substantial material.
    substantial = [c for c in segments if len([w for w in tokens(c.text) if usable(w)]) >= 4]
    picked = s.summarize(substantial if len(substantial) >= limit else segments, limit)
    topics = extract_topics(segments)
    latency_ms = (time.perf_counter() - started) * 1000
    points = [{"start": s.stamp(c.start_ms), "end": s.stamp(c.end_ms), "text": c.text,
               "link": _link(vid, c.start_ms)} for c in picked]
    for topic in topics:
        topic["link"] = _link(vid, topic.pop("start_ms"))
    words_in = _word_count(c.text for c in cues)
    words_out = _word_count(p["text"] for p in points)
    return {"method": "extractive", "timing": _timing(cues), "segments": len(segments),
            "key_points": points, "topics": topics,
            "stats": {"words_in": words_in, "words_out": words_out,
                      "compression_ratio": round(words_out / words_in, 4) if words_in else None,
                      "latency_ms": round(latency_ms, 1)}}


def to_lines(segments):
    """Marker per sentence: its timestamp, or its number for untimed text."""
    lines, by_marker = [], {}
    for index, cue in enumerate(segments, 1):
        if cue.start_ms is None:
            marker = f"#{index}"
        else:
            seconds = cue.start_ms // 1000
            hours, rest = divmod(seconds, 3600)
            marker = f"{rest // 60:02}:{rest % 60:02}"
            if hours:
                marker = f"{hours}:{marker}"
        lines.append(llm.Line(marker, cue.text))
        by_marker.setdefault(marker, cue)
    return lines, by_marker


def _stem(word):
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def support(point, marker, lines, window=2):
    """Share of the point's content words found on the cited line or just after."""
    wanted = {_stem(w) for w in tokens(point) if usable(w)}
    if not wanted:
        return None
    index = next(i for i, line in enumerate(lines) if line.marker == marker)
    near = " ".join(line.text for line in lines[index:index + window + 1])
    return round(len(wanted & {_stem(w) for w in tokens(near)}) / len(wanted), 2)


def analyze_llm(cues, client, limit=8, vid=None):
    started = time.perf_counter()
    calls_before = len(client.calls)
    lines, by_marker = to_lines(s.merge_sentences(cues))
    try:
        raw = llm.summarise(lines, client, limit)
    except ValueError as exc:
        raise llm.LLMError(str(exc)) from exc
    points = []
    for item in raw["key_points"]:
        cue = by_marker[item["marker"]]
        points.append({"start": s.stamp(cue.start_ms), "end": s.stamp(cue.end_ms),
                       "text": item["point"], "link": _link(vid, cue.start_ms),
                       "source_text": cue.text,
                       "support": support(item["point"], item["marker"], lines)})
    words_in = _word_count(c.text for c in cues)
    words_out = _word_count([raw["summary"], *(p["text"] for p in points)])
    calls = client.calls[calls_before:]
    total = lambda key: sum(c[key] or 0 for c in calls)
    return {"method": f"llm:{client.model}", "timing": _timing(cues),
            "summary": raw["summary"], "key_points": points, "topics": raw["topics"],
            "rejected_points": raw["rejected_points"],
            "stats": {"words_in": words_in, "words_out": words_out,
                      "compression_ratio": round(words_out / words_in, 4) if words_in else None,
                      "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                      "chunks": raw["chunks"], "llm_calls": len(calls),
                      "candidate_points": raw["candidate_points"],
                      "rejected_count": len(raw["rejected_points"]),
                      "selection_fallback": raw["selection_fallback"],
                      "input_tokens": total("input_tokens"),
                      "output_tokens": total("output_tokens")}}

# Timestamped transcript summarizer

Long recordings are slow to skim. This tool turns a transcript you already have
(SRT, WebVTT, plain text, or text copied from YouTube's "Show transcript" panel)
into timestamped key points, frequent topics and, optionally, a summary written
by a local LLM. With the video's URL, each timestamp becomes a `&t=` link.

It runs locally and **does not download from or scrape YouTube**.

## Architecture

```mermaid
flowchart LR
    A[SRT / VTT / TXT / pasted text] --> B[Parse and validate]
    B --> C[Merge caption fragments into sentences]
    C --> D[TF-IDF + MMR key sentences]
    C --> E[Topic phrases]
    C --> F[Cut into N sections]
    F -->|one request per section| G[qwen3:4b via Ollama]
    G --> H{Timestamp present<br/>in that section?}
    H -->|no| I[Rejected and counted]
    H -->|yes| J[Summary and topics request]
    D --> K[CLI JSON / Streamlit UI]
    E --> K
    J --> K
    L[Optional video URL] --> K
```

| File | Role |
|---|---|
| `summarizer.py` | Parsers, sentence merging, extractive ranking, CLI |
| `analysis.py` | Builds the report: links, topics, statistics |
| `llm.py` | Ollama client, sectioning, timestamp verification, telemetry |
| `youtube.py` | URL validation and timestamp links (string handling only) |
| `app.py` | Streamlit UI |

## Getting a transcript

Use only transcripts you wrote or are allowed to use.

- **Your own video:** export the captions from YouTube Studio (SRT or VTT).
- **A video whose transcript you may use:** open "Show transcript" under the
  video, select the text, copy it, and paste it into the UI or a `.txt` file.
  Lines such as `0:05` followed by text are recognised as timestamps.
- **Meetings or talks:** use the SRT/VTT export of your recording tool.

Plain text without timestamps works too. Its key points are marked untimed;
timestamps are never estimated.

## Setup and run

Python 3.11. The CLI and the LLM client use only the standard library.

```bash
python -m pip install -r requirements.txt     # Streamlit, for the UI

python summarizer.py samples/talk_checkout_performance.vtt --bullets 8
python summarizer.py samples/meeting_release_planning.srt --video-url "https://youtu.be/<video-id>"
python summarizer.py samples/meeting_release_planning.srt --llm    # needs Ollama
python -m streamlit run app.py                # http://127.0.0.1:8511
```

For `--llm`, install [Ollama](https://ollama.com) and pull `qwen3:4b`.
`.env.example` lists the settings. Requests use `num_ctx` 4096 and structured
JSON output. Each call appends one line (no transcript text) to
`runs/llm_events.jsonl`.

A 30-second walkthrough is in [DEMO.md](DEMO.md).

## Tests

```bash
python -m pip install -r requirements-ci.txt
python -m pytest -q
```

The model is replaced by clearly named test doubles. `test_real_llm.py` calls the
real model and the UI, and is skipped when Ollama or the model is missing.

## Measured results

Reproduce with `python evaluate.py --llm-runs 2`. Raw data:
[`results/benchmark.json`](results/benchmark.json), model outputs:
[`results/outputs.json`](results/outputs.json).

The three sample transcripts are fictional and were written by the project
author, who also hand-labelled 15 key points before any model run. This is a
small, self-made test, not an independent benchmark. A label counts as covered
**by time** if a point starts within 20 s of it, **by wording** if a point
contains the label's keywords, and **both** if one point does both.

Limit of 8 key points for each method:

| Transcript | Method | Wording | Time | Both | Latency | Key-point words / source words |
|---|---|---|---|---|---|---|
| Talk (13 min, 1228 words) | Extractive | 4/8 | 4/8 | 3/8 | 19 ms | 0.13 |
| Talk | qwen3:4b | 4/8 | 6/8 | 3/8 | 52-59 s | 0.10 |
| Meeting (4 min, 435 words) | Extractive | 4/7 | 6/7 | 2/7 | 6 ms | 0.28 |
| Meeting | qwen3:4b | 4/7 | 7/7 | 4/7 | 59-60 s | 0.24 |

- **Timestamps:** the model returned no invented timestamp in the final runs, so
  the rejection path never fired on real output. It is covered by tests.
  A key point whose text cites a time that is not in its section is also
  rejected, and summary sentences and topics with such a time are dropped. Only
  clock forms such as `12:40` are detected, not times written out in words.
- **Short input:** on the 99-second paste sample neither method compresses
  (extractive 1.0, LLM points 0.87).
- **Latency** was measured on a laptop-class machine shared with other work,
  while holding a lock that kept other local model benchmarks from running.
  Ollama splits this model between the CPU and a 4 GB GPU on that machine.
  A later re-run ([`results/benchmark_rerun.json`](results/benchmark_rerun.json))
  gave the same coverage counts but took 50-80 s per transcript, and the wording
  of the meeting summary changed.

### The LLM summary contains factual errors

Reading the generated summaries against the sources showed wrong statements,
recorded in [`results/manual_review.json`](results/manual_review.json). For the
talk, the model says the load time fell to 210 ms. The source says 520 ms, and
210 ms was the cost of one background task. A valid timestamp shows only that the
cited line exists, not that the sentence about it is correct. Treat the summary
as a draft and check it through the links. The extractive points are exact quotes.

### Two earlier prompt designs that did not work

| Run | Map step | Talk (wording/time/both) | Meeting |
|---|---|---|---|
| v1 | Up to K points per large chunk | 3/1/1 | 3/3/2 |
| v2 | One point per marked section, all sections in one request | 1/1/1 | 2/2/1 |
| v3 (current) | One request per section | 4/6/3 | 4/7/4 |

In v1 and v2 the model listed the first lines in order and stopped at the count,
so the second half of the meeting was missing. Outputs are kept in
`results/*_v1_*.json` and `*_v2_*.json`. The design was changed after seeing
these labelled samples, so v3's numbers are optimistic for new transcripts.
Between v1 and v2 a stop-word change also shortened the extractive baseline's
meeting wording score from 5/7 to 4/7.

## Trade-offs

- **Extractive first:** instant, deterministic and quotes the source exactly, but
  picks whole sentences and misses points phrased with rare words.
- **One request per section:** guarantees coverage across the recording, at the
  price of more calls and of forcing a point out of sections with little content
  (greetings get picked).
- **Markers copied by the model, then checked:** simple and transparent. It does
  not verify meaning.

## Limitations

- No speech recognition; a transcript is required.
- English stop words; other languages will rank poorly.
- Auto captions without punctuation are grouped into fixed-size blocks, which
  can cut sentences.
- Inputs are limited to 2 MB and 20,000 cues. Very long transcripts mean very
  long LLM runs on a CPU.
- The `--gguf` option (llama.cpp) from the first version is still present but has
  not been run with a real model (`requirements-optional.txt`).
- The UI is for local, single-user use; it has no authentication.

## Cost

No API fees. Local electricity, about 2.5 GB of disk for the model, and time.

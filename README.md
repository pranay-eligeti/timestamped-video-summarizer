# 08 - Timestamped video transcript summarizer

Offline extractive summarization of a local UTF-8 SRT, WebVTT or plain-text transcript. Uses a real deterministic TF-IDF centroid ranker with a maximal-marginal-relevance (MMR) redundancy penalty; returns original cue text (markup/whitespace normalized), not generated claims. Included fixtures are original fictional transcripts of a 30-second rainwater monitoring prototype.

## Architecture

```mermaid
flowchart LR
    A[Local SRT / VTT / TXT or authorized export] --> B[Parse and normalize]
    B --> C[Source cues and timestamp ranges]
    C --> D[TF-IDF vectors and centroid]
    D --> E[MMR rank and select]
    E --> F[Chronological timestamped extracts]
    F --> G[JSON output]
    F -->|Optional| H[Local GGUF LLM]
    H --> I[Separate unverified overview]
    I --> G
```

## Run and test (Python 3.14, stdlib only)

From this directory:

```powershell
python -B -m unittest -v
python -B summarizer.py demo.srt --bullets 3
python -B summarizer.py --authorized-captions demo.vtt
python -B summarizer.py demo.txt --bullets 2
```

Supply exactly one local file: a positional transcript or `--authorized-captions PATH` for a caption export you own or have permission to process. No scraping, downloading, video decoding, secrets or network access. SRT/VTT output preserves cue start and end times to the millisecond; plain text is split into sentences/lines with null timestamps, never estimated times. Output is JSON. Invalid input exits 2.

Algorithm: tokenize and remove common English stopwords; use sublinear term frequency and smoothed inverse document frequency; sum unit vectors into a document centroid. Select cues greedily by 0.75 × centroid cosine similarity − 0.25 × maximum cosine similarity to selected cues, deduplicate exact normalized text, break ties by source order, then restore chronological order.

Optional LLM: with a compatible `llama-cpp-python` installation and an independently obtained licensed local GGUF text model:

```powershell
python -m pip install -r requirements-optional.txt
python -B summarizer.py demo.srt --gguf "C:\path\to\model.gguf"
```

This performs real local inference on selected extracts only, with a separate `llm_overview_unverified` field; core extracts remain unchanged. An unavailable optional model/dependency exits 2, retains extractive JSON and reports the failure on stderr. No model is bundled.

## Actual evidence

Windows / Python 3.14.6: **15/15 unit tests passed** (exit 0). Covers BOM/CRLF, multiline captions, VTT metadata/identifiers/settings, malformed/empty input, ordering, exact source linkage, deduplication, untimed text and optional LLM failures. All three fixture runs exited 0. SRT and authorized VTT yielded identical three extracts:

| Source range | Extract |
|---|---|
| 00:00:04.000–00:00:10.000 | A sensor measures water level and stores readings locally. |
| 00:00:10.000–00:00:16.000 | The monitoring script compares water level against a threshold. |
| 00:00:16.000–00:00:21.000 | When water level crosses the threshold, a local alert is recorded. |

TXT produced two extracts with null times. Missing GGUF demo exited 2 with the extracts intact; llama-cpp-python is not installed, so real LLM generation was not tested. See `EVIDENCE.txt` for captured output.

## 30-second demo

0–8 s: open `demo.srt` and show timestamps. 8–20 s: run the SRT command and match three extracts to source ranges. 20–26 s: run the TXT command and show null times. 26–30 s: run the unit tests.

## Costs and limitations

$0 external API fees; extraction only uses local CPU and memory. Local LLM adds electricity, RAM/storage and optional hardware/software setup costs; Python 3.14 wheels may not be available. Lexical ranking may miss nuanced or minority topics, may pick partial sentences or repeated paraphrases, and is not a truth checker. Basic UTF-8, blank-line-separated SRT/VTT support; no styled rendering, ASR, video frames, remote captions or timestamp reconstruction. English stopwords and lexical scores are less effective for other languages. The LLM may hallucinate; it is unverified and optional.

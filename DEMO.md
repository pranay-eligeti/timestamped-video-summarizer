# 30-second demo

```bash
python -m streamlit run app.py          # http://127.0.0.1:8511
```

| Time | Action |
|---|---|
| 0-10 s | Choose `talk_checkout_performance.vtt`, paste any YouTube URL you are allowed to use, press **Summarize**. |
| 10-18 s | Click a timestamp: the link opens the video at that second (`&t=`). |
| 18-25 s | `python summarizer.py samples/meeting_release_planning.srt --bullets 5` |
| 25-30 s | `python summarizer.py samples/meeting_release_planning.srt --llm` (needs Ollama with `qwen3:4b`; takes longer than the recording, so run it beforehand). |

The bundled transcripts are fictional, so links built for them point to a video
that does not contain this content.

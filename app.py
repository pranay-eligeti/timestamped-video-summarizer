"""Local Streamlit UI for timestamped transcript summaries."""
import html
import json
from pathlib import Path

import streamlit as st

import analysis
import llm
import summarizer
import youtube

SAMPLES = Path(__file__).resolve().parent / "samples"
NONE = "(none)"


def sample_names():
    return sorted(p.name for p in SAMPLES.glob("*")
                  if p.suffix in {".srt", ".vtt", ".txt"})


def read_input(upload, pasted, sample):
    """Return (cues, label) from whichever input the user filled in."""
    if upload is not None:
        kind = Path(upload.name).suffix.lower().lstrip(".")
        text = summarizer.decode_transcript(upload.getvalue())
        return summarizer.parse_transcript(text, kind), "uploaded file"
    if pasted.strip():
        stripped = pasted.lstrip("\ufeff \n\r")
        if stripped.startswith("WEBVTT"):
            kind, pasted = "vtt", stripped
        else:
            kind = "srt" if "-->" in pasted else "txt"
        return summarizer.parse_transcript(pasted, kind), "pasted text"
    if sample != NONE:
        return summarizer.load_transcript(SAMPLES / sample), sample
    return None, None


def show_html(body):
    """Transcript and model text is HTML-escaped and never parsed as Markdown.

    Markdown escaping is not enough: bare URLs and email addresses still become
    links, and Streamlit directives such as ":material/home:" still run.
    """
    st.html(body)


def show_points(points):
    items = []
    for point in points:
        if point["link"]:
            when = (f'<a href="{html.escape(point["link"])}" target="_blank" '
                    f'rel="noopener noreferrer">{html.escape(point["start"][:8])}</a>')
        elif point["start"]:
            when = f"<code>{html.escape(point['start'][:8])}</code>"
        else:
            when = "(untimed)"
        items.append(f"<li>{when} {html.escape(point['text'])}</li>")
    show_html(f"<ul>{''.join(items)}</ul>")


def show_topics(topics):
    if topics:
        show_html("<p>" + " | ".join(
            html.escape(t["topic"] if isinstance(t, dict) else t) for t in topics)
            + "</p>")


def main():
    st.set_page_config(page_title="Transcript summarizer", layout="centered")
    st.title("Timestamped transcript summarizer")
    st.caption("Runs locally. It never downloads from YouTube: export or copy "
               "a transcript you are allowed to use, then add it here.")

    upload = st.file_uploader("Upload a transcript (SRT, VTT or TXT, max 2 MB)",
                              type=["srt", "vtt", "txt"])
    pasted = st.text_area("or paste a transcript (for example from YouTube's "
                          "'Show transcript' panel)", height=120,
                          max_chars=summarizer.MAX_BYTES)
    sample = st.selectbox("or choose a bundled sample", [NONE, *sample_names()])
    url = st.text_input("YouTube URL of the source video (optional, for links only)")
    limit = st.slider("Key points", 3, 15, 8)
    use_llm = st.checkbox("Also summarise with the local LLM (Ollama, slower)")
    if not st.button("Summarize", type="primary"):
        return
    try:
        cues, label = read_input(upload, pasted, sample)
        if cues is None:
            st.info("Add a transcript first.")
            return
        vid = youtube.video_id(url) if url.strip() else None
        report = analysis.analyze_extractive(cues, limit, vid)
    except (OSError, ValueError) as exc:
        # Parser messages quote the input, and st.error would render Markdown.
        st.error("Could not summarize this input.")
        st.text(str(exc))
        return

    stats = report["stats"]
    st.write(f"{label}: {len(cues)} cues, {stats['words_in']} words, "
             f"timing: {report['timing']}.")
    llm_report = None
    if use_llm:
        try:
            with st.spinner("The local model is reading the transcript..."):
                llm_report = analysis.analyze_llm(cues, llm.OllamaClient(), limit, vid)
        except llm.LLMError as exc:
            st.error(f"LLM summary unavailable: {exc}")
    if llm_report:
        st.header("LLM summary")
        show_html(f"<p>{html.escape(llm_report['summary'])}</p>")
        st.caption("Generated text. Timestamps were checked against the source; "
                   "wording was not fact-checked.")
        show_points(llm_report["key_points"])
        show_topics(llm_report["topics"])
        with st.expander("Source lines behind the LLM points"):
            for point in llm_report["key_points"]:
                st.text(f"{point['start'] or 'untimed'}  {point['source_text']}")
        st.caption(f"{llm_report['stats']['rejected_count']} model point(s) rejected "
                   f"for invalid timestamps; {llm_report['stats']['latency_ms'] / 1000:.0f} s.")
    st.header("Key points (quoted from the source)")
    show_points(report["key_points"])
    st.subheader("Frequent topics")
    show_topics(report["topics"])
    st.download_button("Download JSON", json.dumps(
        {"extractive": report, "llm": llm_report}, indent=2),
        "summary.json", "application/json")


main()

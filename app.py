import hashlib
import html
import io
import re
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import soundfile as sf
import streamlit as st

try:
    from faster_whisper import WhisperModel
    WHISPER_AVAILABLE = True
except Exception:
    WHISPER_AVAILABLE = False

try:
    from jiwer import process_words
    JIWER_AVAILABLE = True
except Exception:
    JIWER_AVAILABLE = False

# PAGE CONFIG

st.set_page_config(
    page_title="LectureWhisper AI",
    page_icon="🎙️",
    layout="wide"
)

# CONFIGURATION

MODEL_SIZE = "tiny"
LANGUAGE = "en"
SAMPLE_RATE = 16000
CHANNELS = 1

WINDOW_SECONDS = 8
UPDATE_EVERY_SECONDS = 2

DEVICE = "cpu"
COMPUTE_TYPE = "int8"

# CUSTOM CSS

st.markdown("""
<style>

.stApp {
    background-color: #0f1117;
    color: white;
}

section[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #374151;
}

/* Desktop: open sidebar sized to its content. [aria-expanded="true"] keeps
   collapsing working; below 768px Streamlit's overlay sidebar is unchanged. */
@media (min-width: 768px) {
    section[data-testid="stSidebar"][aria-expanded="true"] {
        width: 248px !important;
        min-width: 248px !important;
    }
}

/* 16px inner padding left and right (Streamlit default is 20px). Streamlit also
   reserves a scrollbar gutter on both edges (about 10px each); the content is
   short, so drop it to make the 16px the real inset. */
[data-testid="stSidebarContent"] {
    padding-left: 16px;
    padding-right: 16px;
    scrollbar-gutter: auto;
}

/* Top spacing: page titles sit 16px below Streamlit's 3.75rem (60px) top bar */
[data-testid="stMainBlockContainer"] {
    padding-top: calc(3.75rem + 16px);
    padding-bottom: 1rem;
}

/* CSS blocks render as empty elements; hide them so they add no gap above the
   page title or the sidebar product name */
[data-testid="stMain"] [data-testid="stElementContainer"]:has(style),
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(style) {
    display: none;
}

.section-title {
    color: white;
    font-size: 38px;
    font-weight: bold;
    line-height: 1.25;
    margin-bottom: 12px;
    margin-top: 0 !important;  /* overrides the old inline 2.5rem; top padding handles it now */
}

/* Tabs: 8px between the tab bar and the tab content */
[data-testid="stTabs"] [role="tabpanel"] {
    padding-top: 8px;
}

/* Product name: same 40px line box as the page title so both line up, and the
   same 12px left padding as the links so it starts at the icons' x position */
.sidebar-title {
    font-size: 20px;
    font-weight: 700;
    color: #22c55e;
    line-height: 40px;
    padding-left: 12px;
    white-space: nowrap;
}

/* Sidebar page links (st.page_link) */
[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {
    box-sizing: border-box;
    width: 100%;
    height: 40px;
    padding: 0 12px;
    gap: 12px;
    border-radius: 8px;
    margin: 0;
}

/* Streamlit pulls page links together with a -6px margin; reset it so the
   4px container gap is the real gap between links */
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stPageLink"]) {
    margin: 0;
}

[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] p,
[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] span {
    color: #e5e7eb;
}

[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] p {
    font-size: 15px;
}

[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover {
    background: rgba(255, 255, 255, 0.05);
}

.metric-card {
    background: #1f2937;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    border: 1px solid #374151;
}

.metric-value {
    color: #22c55e;
    font-size: 32px;
    font-weight: bold;
}

.metric-label {
    color: #9ca3af;
    font-size: 16px;
}

.status-box {
    background: #1f2937;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #374151;
    margin-bottom: 15px;
}

/* Primary buttons: solid green */
button[kind="primary"],
button[data-testid="stBaseButton-primary"] {
    background: #15803d;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 20px;
    font-size: 16px;
    font-weight: 600;
}

button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover {
    background: #166534;
    color: white;
}

/* Secondary and download buttons: gray outline */
button[kind="secondary"],
button[data-testid="stBaseButton-secondary"],
.stDownloadButton button {
    background: transparent;
    color: #e5e7eb;
    border: 1px solid #374151;
    border-radius: 8px;
    padding: 10px 20px;
    font-size: 16px;
    font-weight: 600;
}

button[kind="secondary"]:hover,
button[data-testid="stBaseButton-secondary"]:hover,
.stDownloadButton button:hover {
    border-color: #22c55e;
}

/* Streamlit wraps the label in a <p> with its own size and weight */
.stButton button p,
.stDownloadButton button p {
    font-size: 16px;
    font-weight: 600;
}

/* Disabled buttons: same look at 40% opacity, no hover effect. A disabled
   primary button stays green so it still reads as the main action. */
.stButton button:disabled,
.stDownloadButton button:disabled {
    opacity: 0.4;
    cursor: not-allowed;
}

button[kind="primary"]:disabled,
button[data-testid="stBaseButton-primary"]:disabled,
button[kind="primary"]:disabled:hover,
button[data-testid="stBaseButton-primary"]:disabled:hover {
    background: #15803d;
    color: white;
    border: none;
}

button[kind="secondary"]:disabled,
button[data-testid="stBaseButton-secondary"]:disabled,
.stDownloadButton button:disabled,
button[kind="secondary"]:disabled:hover,
button[data-testid="stBaseButton-secondary"]:disabled:hover,
.stDownloadButton button:disabled:hover {
    background: transparent;
    color: #e5e7eb;
    border: 1px solid #374151;
}

/* Danger action (Clear transcript) */
.st-key-clear_area button,
.st-key-clear_area button:disabled,
.st-key-clear_area button:disabled:hover {
    color: #ef4444;
    border-color: #ef4444;
}

.st-key-clear_area button:hover {
    color: #ef4444;
    border-color: #ef4444;
    background: rgba(239, 68, 68, 0.1);
}

.st-key-clear_area button:disabled:hover {
    background: transparent;
}

/* Transcribe page: 12px between items inside each column */
.st-key-transcribe_input,
.st-key-transcribe_result {
    gap: 12px;
}

/* Streamlit gives markdown blocks margin-bottom: -16px, which swallows the gap
   under the custom headings and text lines on this page; cancel it here */
.st-key-transcribe_input [data-testid="stMarkdownContainer"],
.st-key-transcribe_result [data-testid="stMarkdownContainer"] {
    margin-bottom: 0;
}

/* Toggle box as tall as the dropdown (40px) and centered, so both sit level */
.st-key-append_toggle {
    min-height: 40px;
    justify-content: center;
}

/* Status line under the Transcribe button */
.st-key-transcribe_status p {
    font-size: 13px;
}

[data-testid="stDataFrame"] {
    background-color: #111827;
}

div[data-testid="stMetric"] {
    background-color: #1f2937;
    border-radius: 15px;
    padding: 15px;
}

</style>
""", unsafe_allow_html=True)

# CHART STYLE

def style_chart(fig, ax):
    fig.patch.set_facecolor("#1f2937")
    ax.set_facecolor("#1f2937")
    for spine in ax.spines.values():
        spine.set_color("#374151")
    ax.tick_params(colors="#9ca3af", labelsize=9)
    ax.xaxis.label.set_color("#e5e7eb")
    ax.yaxis.label.set_color("#e5e7eb")
    ax.title.set_color("#e5e7eb")
    ax.title.set_fontsize(11)
    fig.tight_layout()

# STEP CARDS (shared by the Audio Pipeline and Rolling Window pages)

def code_chip(text):
    """Small code chip that never breaks inside itself."""
    return (
        f"<code style='font-size:12px; color:#9ca3af; white-space:nowrap;'>{text}</code>"
    )


def step_cards_html(steps, arrows=False, margin_top=0, gap=12):
    """Numbered step cards in one row: (name, plain explanation, chips) per step.

    chips is one string, a list of strings, or None for no chips.
    """
    def chips_html(chips):
        if not chips:
            return ""
        if isinstance(chips, str):
            chips = [chips]
        return (
            "<div style='margin-top:auto; display:flex; flex-wrap:wrap; gap:6px;'>"
            + "".join(code_chip(chip) for chip in chips)
            + "</div>"
        )

    def arrow_html(number):
        # Arrow on the right edge of every card but the last. It is absolutely positioned,
        # so the grid widths stay equal: the span is exactly as wide as the gap and starts
        # 1px past the card's padding edge (the border), so the arrow sits centered in the gap.
        if not arrows or number == len(steps):
            return ""
        return (
            f"<span style='position:absolute; top:50%; right:-{gap + 1}px; width:{gap}px; "
            "transform:translateY(-50%); text-align:center; font-size:18px; line-height:1; "
            "color:#22c55e; pointer-events:none;'>→</span>"
        )

    cards = [
        "<div style='position:relative; background:#111827; border:1px solid #374151; "
        "border-radius:10px; padding:12px 14px; display:flex; flex-direction:column; gap:6px;'>"
        "<div style='display:flex; align-items:center; gap:8px;'>"
        "<span style='flex:none; width:20px; height:20px; border-radius:50%; background:#22c55e; "
        "color:#0f1117; font-size:12px; font-weight:700; display:flex; align-items:center; "
        f"justify-content:center;'>{number}</span>"
        f"<span style='font-size:15px; font-weight:700; color:#e5e7eb;'>{name}</span>"
        "</div>"
        f"<div style='font-size:14px; color:#d1d5db; line-height:1.45;'>{text}</div>"
        + chips_html(chips)
        + arrow_html(number)
        + "</div>"
        for number, (name, text, chips) in enumerate(steps, start=1)
    ]
    return (
        f"<div style='display:grid; grid-template-columns:repeat({len(cards)}, minmax(0, 1fr)); "
        f"align-items:stretch; gap:{gap}px; margin-top:{margin_top}px;'>{''.join(cards)}</div>"
    )

# MODEL LOADER & AUDIO RESAMPLER

@st.cache_resource
def load_whisper_model(model_size=MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE):
    if not WHISPER_AVAILABLE:
        return None
    return WhisperModel(model_size, device=device, compute_type=compute_type)

def prepare_audio_16k_mono(audio_bytes: bytes) -> np.ndarray:
    """Decode browser audio bytes into 16 kHz mono float32 numpy array."""
    data, orig_sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    if orig_sr != SAMPLE_RATE and len(data) > 0:
        duration = len(data) / orig_sr
        target_length = int(duration * SAMPLE_RATE)
        data = np.interp(
            np.linspace(0.0, duration, target_length, endpoint=False),
            np.linspace(0.0, duration, len(data), endpoint=False),
            data
        ).astype(np.float32)
    return data.astype(np.float32)

def array_to_wav_bytes(audio: np.ndarray) -> bytes:
    """Convert float32 mono array to 16-bit PCM WAV bytes."""
    audio_int16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio_int16.tobytes())
    return buf.getvalue()

def normalize_text(text: str) -> str:
    """Lowercase and strip punctuation so WER only counts word differences."""
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()

# Initialize session state
SESSION_DEFAULTS = {
    "latest_transcript": "",
    "latest_latency": None,
    "latest_duration": None,
    "latest_language": None,
    "latest_language_prob": None,
    "status_message": "Ready. Record or upload audio to start.",
    "last_audio_bytes": None,
    "last_audio_hash": None,
}
for state_key, default_value in SESSION_DEFAULTS.items():
    if state_key not in st.session_state:
        st.session_state[state_key] = default_value

# PAGES

def page_transcribe():
    """Record or upload a clip and transcribe it with Faster-Whisper."""
    language_names = {"en": "English", "id": "Indonesian", None: "Auto-detect"}

    def heading(text, first=False):
        # 12px column gap + 8px margin = 20px between sections
        margin = "0" if first else "8px 0 0"
        st.markdown(
            f"<div style='font-size:16px; font-weight:700; color:#e5e7eb; margin:{margin};'>{text}</div>",
            unsafe_allow_html=True
        )

    st.markdown(
        '<div class="section-title" style="font-size:32px; margin-top:2.5rem;">Transcribe</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns([2, 3], gap="large")

    # LEFT: input (audio source, settings, Transcribe)
    with left, st.container(key="transcribe_input"):
        heading("1. Audio", first=True)

        # Exactly one audio source is active, so the user always knows what gets transcribed
        audio_source = st.radio(
            "Audio source", ["Microphone", "Upload file"],
            horizontal=True, label_visibility="collapsed"
        )

        audio_source_bytes = None

        if audio_source == "Microphone":
            recorded_audio = st.audio_input("Click the microphone to start and stop recording")
            if recorded_audio is not None:
                audio_source_bytes = recorded_audio.getvalue()
        else:
            uploaded_audio = st.file_uploader(
                "Upload a WAV, MP3, OGG or FLAC file",
                type=["wav", "mp3", "ogg", "flac"]
            )
            if uploaded_audio is not None:
                audio_source_bytes = uploaded_audio.getvalue()

        heading("2. Settings")

        set_col1, set_col2 = st.columns([1, 1], vertical_alignment="bottom")
        with set_col1:
            lang_arg = st.selectbox(
                "Language", ["en", "id", None],
                format_func=lambda code: language_names[code]
            )
        with set_col2, st.container(key="append_toggle"):
            append_mode = st.toggle(
                "Add to existing text", value=True,
                help="On: new text is added after the current transcript. Off: new text replaces it."
            )

        if st.button("Transcribe", type="primary", width="stretch",
                     disabled=audio_source_bytes is None):
            audio_hash = hashlib.sha1(audio_source_bytes).hexdigest()

            if not WHISPER_AVAILABLE:
                st.error("`faster-whisper` is not installed in this environment.")
            elif (
                append_mode
                and audio_hash == st.session_state["last_audio_hash"]
                and st.session_state["latest_transcript"]
            ):
                st.info("This clip is already in the transcript.")
            else:
                with st.spinner(f"Running Faster-Whisper ({MODEL_SIZE}) inference..."):
                    try:
                        audio_array = prepare_audio_16k_mono(audio_source_bytes)
                        whisper_model = load_whisper_model()

                        inference_start = time.time()
                        segments, info = whisper_model.transcribe(
                            audio_array,
                            language=lang_arg,
                            beam_size=1,
                            vad_filter=True,
                            condition_on_previous_text=False
                        )
                        new_text = " ".join(segment.text.strip() for segment in segments).strip()
                        inference_seconds = time.time() - inference_start

                        st.session_state["latest_latency"] = inference_seconds
                        st.session_state["latest_duration"] = len(audio_array) / SAMPLE_RATE
                        st.session_state["latest_language"] = info.language
                        st.session_state["latest_language_prob"] = info.language_probability
                        st.session_state["last_audio_bytes"] = array_to_wav_bytes(audio_array)
                        st.session_state["last_audio_hash"] = audio_hash
                        language_name = language_names.get(info.language, info.language)
                        st.session_state["status_message"] = (
                            f"Done. Detected language: {language_name} "
                            f"({info.language_probability * 100:.0f}%)."
                        )

                        if new_text:
                            if append_mode and st.session_state["latest_transcript"]:
                                st.session_state["latest_transcript"] += " " + new_text
                            else:
                                st.session_state["latest_transcript"] = new_text
                            st.toast(f"Added {len(new_text.split())} words")
                        else:
                            st.info("No speech detected in the audio clip (filtered by VAD).")

                    except Exception as exc:
                        st.session_state["status_message"] = "Transcription failed. See the error above."
                        st.error(f"Transcription failed: {exc}")

        # Status line directly under the button
        if audio_source_bytes is None:
            status_text = "Record or upload audio to enable Transcribe."
        elif st.session_state["status_message"] == SESSION_DEFAULTS["status_message"]:
            status_text = "Ready. Click Transcribe."
        else:
            status_text = st.session_state["status_message"]
        with st.container(key="transcribe_status"):
            st.caption(status_text)

    # RIGHT: result (transcript, stats, actions)
    with right, st.container(key="transcribe_result"):
        heading("3. Transcript", first=True)

        transcript_text = st.text_area(
            "Transcript",
            value=st.session_state["latest_transcript"],
            height=300,
            placeholder="Your transcript will appear here.",
            label_visibility="collapsed"
        )
        st.session_state["latest_transcript"] = transcript_text

        # One quiet stats line instead of large metric cards
        word_count = len(transcript_text.split())
        stats = [f"{word_count} words"]
        latency = st.session_state["latest_latency"]
        duration = st.session_state["latest_duration"]
        if latency is not None and duration:
            stats += [
                f"{duration:.1f} s audio",
                f"transcribed in {latency:.2f} s",
                f"{latency / duration:.2f}x real time",
            ]
        st.markdown(
            "<div style='font-size:14px; color:#9ca3af;'>"
            + " &nbsp;·&nbsp; ".join(stats) + "</div>",
            unsafe_allow_html=True
        )

        # Actions: downloads on the left, Clear on the right. Buttons are always
        # shown and disabled when empty, so the layout does not jump.
        act_col1, act_col2, act_col3 = st.columns([1, 1, 1])
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        with act_col1:
            st.download_button(
                label="Download .txt",
                data=st.session_state["latest_transcript"] or "",
                file_name=f"lecture_transcript_{timestamp}.txt",
                mime="text/plain",
                icon=":material/download:",
                disabled=not st.session_state["latest_transcript"]
            )

        with act_col2:
            st.download_button(
                label="Download .wav",
                data=st.session_state["last_audio_bytes"] or b"",
                file_name=f"lecture_recording_{timestamp}.wav",
                mime="audio/wav",
                icon=":material/download:",
                disabled=not st.session_state["last_audio_bytes"]
            )

        with act_col3:
            with st.container(key="clear_area", horizontal_alignment="right"):
                if st.button(
                    "Clear",
                    icon=":material/delete:",
                    disabled=not st.session_state["latest_transcript"]
                ):
                    st.session_state["latest_transcript"] = ""
                    st.session_state["latest_latency"] = None
                    st.session_state["latest_duration"] = None
                    st.session_state["latest_language"] = None
                    st.session_state["latest_language_prob"] = None
                    st.session_state["last_audio_bytes"] = None
                    st.session_state["last_audio_hash"] = None
                    st.session_state["status_message"] = "Cleared."
                    st.rerun()


def page_wer():
    """Score a transcript against a reference with Word Error Rate."""
    st.markdown(
        '<div class="section-title" style="font-size:32px; margin-top:2.5rem;">WER Evaluation</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div style='
        background-color:#111827;
        padding:20px;
        border-radius:15px;
        color:white;
    '>

    To measure transcription quality objectively, the recognized output is compared against a ground-truth
    reference transcript using <b>Word Error Rate (WER)</b>:

    </div>
    """, unsafe_allow_html=True)

    st.latex(r"\text{WER} = \frac{S + D + I}{N}")

    st.markdown(
        "where\n"
        "- $S$ = substitutions,\n"
        "- $D$ = deletions,\n"
        "- $I$ = insertions, and\n"
        "- $N$ = total words in the reference text."
    )

    st.space(8)

    col1, col2 = st.columns(2)

    with col1:
        reference_text = st.text_area(
            "Reference Transcript (Ground Truth)",
            value="good morning everyone welcome to today's lecture",
            height=100
        )

    with col2:
        recognized_text = st.text_area(
            "Recognized Transcript (Model Output)",
            value=st.session_state["latest_transcript"] if st.session_state["latest_transcript"] else "good morning everyone welcome to the lecture",
            height=100
        )
        if st.session_state["latest_transcript"]:
            st.caption("Filled from your latest transcript on the Transcribe page.")

    calculate = st.button("Calculate WER", type="primary")
    st.caption("Both texts are lowercased and punctuation is removed before scoring.")

    if calculate:

        ref_norm = normalize_text(reference_text)
        hyp_norm = normalize_text(recognized_text)

        if not ref_norm or not hyp_norm:
            st.warning("Both texts need at least one word after removing punctuation.")
        elif not JIWER_AVAILABLE:
            st.error("`jiwer` is not installed. Run `pip install jiwer` to compute WER.")
        else:
            out = process_words(ref_norm, hyp_norm)
            ref_words = out.references[0]
            hyp_words = out.hypotheses[0]

            st.space(8)

            metric_cards = [
                (f"{out.wer * 100:.1f}%", "Word Error Rate"),
                (out.substitutions, "Substitutions (S)"),
                (out.deletions, "Deletions (D)"),
                (out.insertions, "Insertions (I)"),
            ]
            for col, (value, label) in zip(st.columns(4), metric_cards):
                with col:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{value}</div>
                        <div class="metric-label">{label}</div>
                    </div>
                    """, unsafe_allow_html=True)

            st.caption(f"N = {len(ref_words)} reference words. {out.hits} words matched.")

            st.space(8)

            # Word alignment view: color each word by its alignment operation
            correct_style = "color:#e5e7eb;"
            sub_style = "color:#f59e0b;"
            del_style = "color:#ef4444; text-decoration:line-through;"
            ins_style = "color:#3b82f6; text-decoration:underline;"

            def word_span(word, style):
                return f'<span style="{style}">{html.escape(word)}</span>'

            aligned = []
            for chunk in out.alignments[0]:
                ref_chunk = ref_words[chunk.ref_start_idx:chunk.ref_end_idx]
                hyp_chunk = hyp_words[chunk.hyp_start_idx:chunk.hyp_end_idx]
                if chunk.type == "equal":
                    aligned += [word_span(w, correct_style) for w in ref_chunk]
                elif chunk.type == "substitute":
                    for ref_w, hyp_w in zip(ref_chunk, hyp_chunk):
                        aligned.append(word_span(ref_w, del_style) + " " + word_span(hyp_w, sub_style))
                elif chunk.type == "delete":
                    aligned += [word_span(w, del_style) for w in ref_chunk]
                elif chunk.type == "insert":
                    aligned += [word_span(w, ins_style) for w in hyp_chunk]

            legend = " &middot; ".join([
                word_span("Correct", correct_style),
                word_span("Substituted", sub_style),
                word_span("Deleted", del_style),
                word_span("Inserted", ins_style),
            ])

            st.markdown(
                '<div style="font-size:20px; font-weight:600; color:white;">Word Alignment</div>',
                unsafe_allow_html=True
            )
            st.markdown(f'<div style="font-size:14px;">{legend}</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div style='
                background-color:#111827;
                padding:20px;
                border-radius:15px;
                font-size:18px;
                line-height:1.8;
            '>{" ".join(aligned)}</div>
            """, unsafe_allow_html=True)
            st.space(48)


@st.cache_data(show_spinner=False)
def pipeline_chart_png(kind, block_seconds, block_samples, block_ms, min_context_seconds):
    """Render one Audio Pipeline chart to PNG bytes (same output as st.pyplot)."""
    fig, ax = plt.subplots(figsize=(5, 3))
    if kind == "signal":
        t = np.linspace(0, block_seconds, block_samples, endpoint=False)
        simulated_wave = 0.5 * np.sin(2 * np.pi * 220 * t) + 0.25 * np.sin(2 * np.pi * 440 * t)
        visible = t < 0.020
        ax.plot(t[visible] * 1000, simulated_wave[visible], color="#22c55e", linewidth=1.5)
        ax.set_title(f"Audio Signal (first 20 ms of one {block_ms} ms block)")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Amplitude")
    else:
        window_bar = ax.barh([0], [WINDOW_SECONDS], left=0, height=0.5, color="#374151",
                             label=f"Rolling window ({WINDOW_SECONDS} s)")
        min_line = ax.axvline(min_context_seconds, color="#3b82f6", linestyle="--", linewidth=1.5,
                              label=f"Min context {min_context_seconds} s")
        update_line = ax.axvline(UPDATE_EVERY_SECONDS, color="#f59e0b", linestyle="--", linewidth=1.5,
                                 label=f"Update every {UPDATE_EVERY_SECONDS} s")
        ax.set_xlim(0, WINDOW_SECONDS)
        ax.set_ylim(-0.5, 0.5)
        ax.set_yticks([])
        ax.set_xlabel("Time (seconds)")
        ax.set_title("Buffer Thresholds (seconds)")
        ax.legend(handles=[window_bar, min_line, update_line],
                  loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, frameon=False,
                  fontsize=8, labelcolor="#e5e7eb")
    style_chart(fig, ax)
    # Same settings st.pyplot uses, so the charts look exactly as before
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return buffer.getvalue()


def page_pipeline():
    """Audio and pipeline configuration of the streaming notebook."""
    # Notebook streaming values (main.ipynb): 250 ms callback blocks, 1.5 s minimum context
    block_seconds = 0.25
    block_ms = int(block_seconds * 1000)
    block_samples = int(block_seconds * SAMPLE_RATE)
    min_context_seconds = 1.5

    st.markdown(
        '<div class="section-title" style="font-size:32px; margin-top:2.5rem;">Audio Pipeline</div>',
        unsafe_allow_html=True
    )

    st.markdown(f"""
    <div style='
        background-color:#111827;
        padding:20px;
        border-radius:15px;
        color:white;
    '>
    <div style='font-size:16px; color:#e5e7eb; line-height:1.6;'>
    Real-time speech recognition requires balancing transcription accuracy against inference latency. First, the audio is converted into the format Whisper needs. Then silent parts are skipped and a small, fast Whisper model writes
    the text. The settings were chosen so the app runs quickly on a normal laptop CPU, with no GPU needed.
    </div>
    </div>
    """, unsafe_allow_html=True)

    st.space(8)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{SAMPLE_RATE // 1000} kHz</div>
            <div class="metric-label">Sample Rate (Mono)</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{WINDOW_SECONDS}s</div>
            <div class="metric-label">Rolling Window</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{UPDATE_EVERY_SECONDS}s</div>
            <div class="metric-label">Update Interval</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{COMPUTE_TYPE.upper()}</div>
            <div class="metric-label">Model Precision ({MODEL_SIZE})</div>
        </div>
        """, unsafe_allow_html=True)

    st.space(8)

    col1, col2 = st.columns(2)

    # The charts only depend on fixed settings, so they are rendered to PNG once and cached.
    # The bytes never change, so the browser can also reuse the image on later visits.
    with col1:
        st.image(pipeline_chart_png("signal", block_seconds, block_samples, block_ms,
                                    min_context_seconds), width="content")

    with col2:
        st.image(pipeline_chart_png("thresholds", block_seconds, block_samples, block_ms,
                                    min_context_seconds), width="content")


def page_rolling_window():
    """Rolling audio buffer and VAD used by the streaming notebook."""
    # Notebook streaming value (main.ipynb): minimum audio context before inference
    min_context_seconds = 1.5
    window_samples = int(WINDOW_SECONDS * SAMPLE_RATE)

    st.markdown(
        '<div class="section-title" style="font-size:32px; margin-top:2.5rem;">Rolling Window & VAD</div>',
        unsafe_allow_html=True
    )

    # Four steps: plain explanation only, no code chip
    steps = [
        (
            f"Keep the last {WINDOW_SECONDS} s",
            f"New audio is added at the end. Audio older than {WINDOW_SECONDS} s is dropped "
            f"(first in, first out).",
            None,
        ),
        (
            f"Wait for {min_context_seconds} s",
            "With less audio, Whisper has too little context and makes more mistakes.",
            None,
        ),
        (
            "Skip silence",
            "On silence or noise, Whisper can invent words that were never said "
            "(called hallucination).",
            None,
        ),
        (
            "Read each window alone",
            "Windows overlap, so the old text is not used as a hint. Otherwise one mistake "
            "can repeat in every update.",
            None,
        ),
    ]

    st.markdown(f"""
    <div style='line-height:1.5;'>
    <div style='font-size:16px; color:#e5e7eb;'>
    Whisper is made for short clips, not a never-ending lecture. To show text while the lecturer
    is still talking, the streaming version (main.ipynb) transcribes only the most recent
    {WINDOW_SECONDS} seconds of audio, and repeats this every {UPDATE_EVERY_SECONDS} seconds.
    </div>
    {step_cards_html(steps, margin_top=12)}
    </div>
    """, unsafe_allow_html=True)

    st.space(8)

    tab1, tab2 = st.tabs([
        ":material/view_timeline: Timeline",
        ":material/account_tree: Worker Pipeline"
    ])

    with tab1:
        elapsed_sec = st.slider("Recording time (seconds)", 2, 20, 10)
        start_win = max(0, elapsed_sec - WINDOW_SECONDS)

        # Status line replaces the chart title and the old caption under the chart
        if elapsed_sec <= WINDOW_SECONDS:
            status_line = (
                f"After {elapsed_sec} s of recording, the model reads all {elapsed_sec} s. "
                f"Nothing is dropped yet (the window holds up to {WINDOW_SECONDS} s)."
            )
        else:
            status_line = (
                f"After {elapsed_sec} s of recording, the model reads seconds {start_win} to "
                f"{elapsed_sec} (the last {WINDOW_SECONDS} s). Seconds 0 to {start_win} are dropped."
            )
        next_update = f"Next update at {elapsed_sec + UPDATE_EVERY_SECONDS} s."
        st.markdown(
            f'<div style="font-size:15px; color:#e5e7eb;">{status_line} '
            f'<span style="color:#9ca3af;">{next_update}</span></div>',
            unsafe_allow_html=True
        )

        fig, ax = plt.subplots(figsize=(8, 1.6))
        dropped_bar = ax.barh([0], [start_win], left=0, height=0.5, color="#374151",
                              label="Dropped")
        window_bar = ax.barh([0], [elapsed_sec - start_win], left=start_win, height=0.5, color="#22c55e",
                             label=f"Sent to the model (last {WINDOW_SECONDS} s)")
        # "Now" marker: line through the bar, label just above it (bar spans -0.25 to 0.25)
        ax.plot([elapsed_sec, elapsed_sec], [-0.4, 0.3], color="#e5e7eb", linewidth=1.5)
        ax.text(elapsed_sec, 0.31, "Now", ha="center", va="bottom", fontsize=9, color="#e5e7eb")
        ax.set_xlim(0, 21)
        ax.set_xticks(np.arange(0, 22, 2))
        ax.set_ylim(-0.5, 0.6)  # headroom above the bar for the "Now" label
        ax.set_yticks([])
        ax.set_xlabel("Time (seconds)", fontsize=9)
        style_chart(fig, ax)
        # Legend is added after tight_layout so the bar row is not shrunk to fit it;
        # st.pyplot saves with bbox_inches="tight", so the legend is still included.
        # It sits above the plot area (top right), where the old title was.
        ax.legend(handles=[dropped_bar, window_bar],
                  loc="lower right", bbox_to_anchor=(1, 1.02), ncol=2, frameon=False,
                  fontsize=9, labelcolor="#e5e7eb")
        # st.pyplot saves at dpi=200, so pin the display width to the figure's real size
        st.pyplot(fig, width=int(fig.get_figwidth() * fig.dpi))
        plt.close(fig)

    with tab2:
        pipeline_df = pd.DataFrame({
            "Stage": [
                "1. Audio Capture",
                "2. Thread-Safe Deque",
                "3. Buffer Cap Enforcement",
                "4. VAD Filtering",
                "5. Greedy Decoding"
            ],
            "Setting / Method": [
                f"{SAMPLE_RATE:,} Hz mono float32",
                "queue.Queue to deque() under threading.Lock",
                f"Trim excess > {window_samples:,} samples ({WINDOW_SECONDS}s)",
                "vad_filter=True",
                "beam_size=1, condition_on_previous_text=False"
            ],
            "Purpose": [
                "Standardizes sample rate for Whisper acoustic encoder",
                "Prevents race conditions between audio & UI threads",
                "Bounds memory and keeps inference latency constant",
                "Skips silent pauses to avoid Whisper repetition",
                "Maximizes CPU inference speed for live updates"
            ]
        })
        st.table(pipeline_df.set_index("Stage"))


# NAVIGATION

transcribe = st.Page(page_transcribe, title="Transcribe",
                     icon=":material/mic:", url_path="transcribe",
                     default=True)
wer_page = st.Page(page_wer, title="WER Evaluation",
                   icon=":material/rule:", url_path="wer")
pipeline = st.Page(page_pipeline, title="Audio Pipeline",
                   icon=":material/graphic_eq:", url_path="pipeline")
rolling = st.Page(page_rolling_window, title="Rolling Window",
                  icon=":material/view_timeline:",
                  url_path="rolling-window")

nav = st.navigation([transcribe, wer_page, pipeline, rolling],
                    position="hidden")

# The page_title above would otherwise be used on every page; give each page its own tab title.
st.set_page_config(page_title=f"{nav.title} · LectureWhisper AI")

# SIDEBAR

# st.page_link has no active-state attribute in the DOM, so highlight the
# current page's link by its href (the default page has an empty href).
st.sidebar.markdown(f"""
<style>
[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][href="{nav.url_path}"] {{
    background: rgba(34, 197, 94, 0.12);
}}
[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][href="{nav.url_path}"] p,
[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][href="{nav.url_path}"] span {{
    color: #22c55e;
}}
</style>
""", unsafe_allow_html=True)

st.sidebar.markdown('<div class="sidebar-title">LectureWhisper AI</div>', unsafe_allow_html=True)

# 20px between the product name and the first link: 4px of space plus
# the sidebar's 16px element gap
st.sidebar.space(4)

# One container with a 4px gap, so all four links are evenly spaced
nav_links = st.sidebar.container(gap="xxsmall")
nav_links.page_link(transcribe)
nav_links.page_link(wer_page)
nav_links.page_link(pipeline)
nav_links.page_link(rolling)

nav.run()

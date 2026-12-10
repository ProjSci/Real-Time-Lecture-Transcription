import io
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
    from jiwer import wer
    JIWER_AVAILABLE = True
except Exception:
    JIWER_AVAILABLE = False

# PAGE CONFIG

st.set_page_config(
    page_title="Live Lecture Transcription AI",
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
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

.block-container {
    padding-top: 1rem;
    padding-bottom: 1rem;
}

.main-title {
    font-size: 50px;
    font-weight: bold;
    text-align: center;
    color: white;
}

.section-title {
    color: white;
    font-size: 38px;
    font-weight: bold;
    margin-bottom: 20px;
}

.sidebar-title {
    font-size: 26px;
    font-weight: bold;
    color: #22c55e !important;
}

.sidebar-subtitle {
    font-size: 14px;
    color: #d1d5db !important;
}

.metric-card {
    background: #1f2937;
    padding: 25px;
    border-radius: 18px;
    text-align: center;
    border: 1px solid #374151;
}

.metric-value {
    color: #22c55e;
    font-size: 36px;
    font-weight: bold;
}

.metric-label {
    color: #d1d5db;
    font-size: 16px;
}

.status-box {
    background: #1f2937;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #374151;
    margin-bottom: 15px;
}

.stButton>button {
    width: 100%;
    background: linear-gradient(90deg, #15803d, #22c55e);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 14px;
    font-size: 18px;
    font-weight: bold;
}

.stButton>button:hover {
    background: linear-gradient(90deg, #166534, #16a34a);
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

# Initialize session state
if "latest_transcript" not in st.session_state:
    st.session_state["latest_transcript"] = ""
if "latest_latency" not in st.session_state:
    st.session_state["latest_latency"] = None
if "status_message" not in st.session_state:
    st.session_state["status_message"] = "Ready — record from your browser microphone or upload audio."
if "last_audio_bytes" not in st.session_state:
    st.session_state["last_audio_bytes"] = None

# SIDEBAR

st.sidebar.markdown(
    '<div class="sidebar-title">LectureWhisper AI</div>',
    unsafe_allow_html=True
)

st.sidebar.markdown(
    '<div class="sidebar-subtitle">Real-Time ASR Lecture Transcriber</div>',
    unsafe_allow_html=True
)

st.sidebar.markdown(
    "<hr style='border:1px solid #d1d5db;'>",
    unsafe_allow_html=True
)

menu = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "📊 Step 1: Audio & Pipeline Config",
        "🧹 Step 2: Rolling Window Buffer",
        "🌡️ Step 3: WER Evaluation",
        "🎙️ Step 4: Live Transcription Demo"
    ]
)

st.sidebar.markdown(
    "<hr style='border:1px solid #d1d5db;'>",
    unsafe_allow_html=True
)

st.sidebar.markdown("""
<div class="footer-text">
<b>Automatic Speech Recognition</b><br><br>
Model: <code>faster-whisper (tiny)</code><br>
Compute: <code>CPU / int8</code><br>
Sample Rate: <code>16,000 Hz (Mono)</code>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown(
    "<hr style='border:1px solid #d1d5db;'>",
    unsafe_allow_html=True
)

st.sidebar.markdown("""
<div class="footer-text" style="text-align:center;">
Speech Recognition Project<br>
Binus University
</div>
""", unsafe_allow_html=True)

# HOME

if menu == "🏠 Home":

    st.markdown(
        '<br><div class="main-title">🎙️ Real-Time Lecture Transcription</div>',
        unsafe_allow_html=True
    )

    left, center, right = st.columns([1, 2, 1])

    with center:
        st.image(
            "https://www.cti.com/wp-content/uploads/2019/08/iStock_000021440848Large.jpg",
            width=800
        )

    st.write("")

    st.markdown("""
    <div style='
        background-color:#111827;
        padding:20px;
        border-radius:15px;
        color:white;
    '>

    <h3>📌 About This Project</h3>

    LectureWhisper AI is an Automatic Speech Recognition (ASR) web application powered by 
    <b>Faster-Whisper</b>. It captures browser microphone audio, resamples it to 16 kHz mono, 
    and performs low-latency CPU inference with Voice Activity Detection (VAD) filtering.

    </div>
    <br>
    <div style='
        background-color:#111827;
        padding:20px;
        border-radius:15px;
        color:white;
    '>

    <h3>⚙️ Core Architecture & Parameters</h3>
    • <b>Acoustic Model:</b> Faster-Whisper (<code>tiny</code>, <code>int8</code> quantization on CPU)<br>
    • <b>Audio Stream:</b> 16,000 Hz sample rate, 1 channel (mono), <code>float32</code><br>
    • <b>Sliding Window:</b> 8-second rolling context updated every 2 seconds<br>
    • <b>Evaluation Metric:</b> Word Error Rate (WER) via <code>jiwer</code>

    </div>
    <br>
    <div style='
        background-color:#111827;
        padding:20px;
        border-radius:15px;
        color:white;
    '>

    <h3>⏳ Project Flow</h3>
    1. <b>Audio & Pipeline Config</b> — Inspects streaming parameters, quantization specs, and signal framing.<br><br>
    2. <b>Rolling Window Buffer</b> — Visualizes how the 8-second deque buffer trims excess samples and triggers VAD.<br><br>
    3. <b>WER Evaluation</b> — Computes Word Error Rate (WER) against reference lecture transcripts.<br><br>
    4. <b>Live Transcription Demo</b> — Records browser microphone audio or uploads clips, transcribes with Whisper, and downloads <code>.txt</code> and <code>.wav</code> files.

    </div>
    <br>
    <div style='
        background-color:#111827;
        padding:20px;
        border-radius:15px;
        color:white;
    '>
    
    <h3>👥Project Team</h3>
        Group 9 - LC01<br>
        1. Samuel Christoff      - 2802403706<br>
        2. Jovin Prasetia Willim - 2802398100<br>
        3. Kevin Richie Jan      - 2802415763

    </div>

    <br>
    """, unsafe_allow_html=True)

# STEP 1: AUDIO & PIPELINE CONFIG

elif menu == "📊 Step 1: Audio & Pipeline Config":

    st.markdown(
        '<br><div class="section-title">📊 Audio & Pipeline Configuration</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div style='
        background-color:#111827;
        padding:20px;
        border-radius:15px;
        color:white;
    '>

    Real-time speech recognition requires balancing transcription accuracy against inference latency. 
    By processing 16 kHz mono audio in 250 ms chunks (4,000 samples per callback) and running an <code>int8</code>-quantized 
    Whisper Tiny model on CPU with <code>beam_size=1</code>, the pipeline achieves sub-second inference cycles suitable 
    for live classroom lectures.

    </div>
    """, unsafe_allow_html=True)

    st.write("")

    if st.button("Inspect Pipeline Metrics"):

        st.success("Configuration parameters loaded successfully!")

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

        st.write("")

        col1, col2 = st.columns(2)

        with col1:
            fig, ax = plt.subplots(figsize=(5, 4))
            t = np.linspace(0, 0.25, int(0.25 * SAMPLE_RATE))
            simulated_wave = 0.5 * np.sin(2 * np.pi * 220 * t) + 0.25 * np.sin(2 * np.pi * 440 * t)
            ax.plot(t * 1000, simulated_wave, color="#22c55e")
            ax.set_title("Single Callback Block (250 ms = 4,000 Samples)")
            ax.set_xlabel("Time (ms)")
            ax.set_ylabel("Amplitude (float32)")
            st.pyplot(fig)

        with col2:
            fig, ax = plt.subplots(figsize=(5, 4))
            steps = ["Min Buffer\n(1.5s)", "Update Step\n(2.0s)", "Full Window\n(8.0s)"]
            samples = [int(1.5 * SAMPLE_RATE), int(2.0 * SAMPLE_RATE), int(8.0 * SAMPLE_RATE)]
            ax.bar(steps, samples, color=["#3b82f6", "#f59e0b", "#22c55e"])
            ax.set_title("Buffer Thresholds (Samples @ 16 kHz)")
            ax.set_ylabel("Sample Count")
            st.pyplot(fig)

# STEP 2: ROLLING WINDOW BUFFER

elif menu == "🧹 Step 2: Rolling Window Buffer":

    st.markdown(
        '<br><div class="section-title">🧹 Rolling Audio Buffer & VAD</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div style='
        background-color:#111827;
        padding:20px;
        border-radius:15px;
        color:white;
    '>

    Instead of waiting until the end of a lecture to transcribe, the worker maintains a 
    <code>collections.deque</code> capped at <code>128,000</code> samples (8 seconds). Before passing audio to 
    <code>model.transcribe()</code>, the pipeline applies:

    <ul>
        <li><b>Minimum Context Gate:</b> Waits until at least 1.5 seconds (24,000 samples) are buffered.</li>
        <li><b>FIFO Trimming:</b> Discards oldest samples once buffer length exceeds <code>WINDOW_SECONDS * SAMPLE_RATE</code>.</li>
        <li><b>Silero VAD Filter:</b> Strips non-speech silence frames (<code>vad_filter=True</code>) to prevent hallucinations.</li>
        <li><b>Independent Context:</b> Sets <code>condition_on_previous_text=False</code> so overlapping windows do not loop.</li>
    </ul>

    </div>
    """, unsafe_allow_html=True)

    st.write("")

    if st.button("Simulate Sliding Window"):

        st.success("Sliding window simulation loaded!")

        tab1, tab2 = st.tabs([
            "📐 Sliding Window Timeline",
            "⚙️ Worker Pipeline Breakdown"
        ])

        with tab1:
            elapsed_sec = st.slider("Simulated Recording Time (seconds)", 2, 20, 10)
            start_win = max(0, elapsed_sec - WINDOW_SECONDS)

            fig, ax = plt.subplots(figsize=(8, 2.5))
            ax.barh(["Full Audio"], [elapsed_sec], color="#374151", height=0.4, label="Recorded Audio")
            ax.barh(["Active Window"], [elapsed_sec - start_win], left=[start_win], color="#22c55e", height=0.4, label="8s Inference Window")
            ax.set_xlim(0, 22)
            ax.set_xlabel("Time (seconds)")
            ax.set_title(f"At t = {elapsed_sec}s → Model transcribes [{start_win}s – {elapsed_sec}s]")
            ax.legend(loc="upper left")
            st.pyplot(fig)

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
                    "16,000 Hz mono float32",
                    "queue.Queue -> deque() under threading.Lock",
                    "Trim excess > 128,000 samples (8s)",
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
            st.dataframe(pipeline_df, use_container_width=True)

# STEP 3: WER EVALUATION

elif menu == "🌡️ Step 3: WER Evaluation":

    st.markdown("<br>", unsafe_allow_html=True)
    st.title("🌡️ Word Error Rate (WER) Evaluation")

    st.write("""
    To measure transcription quality objectively, the recognized output is compared against a ground-truth 
    reference transcript using **Word Error Rate (WER)**:
    """)

    st.latex(r"\text{WER} = \frac{S + D + I}{N}")

    st.write("""
    where $S$ = substitutions, $D$ = deletions, $I$ = insertions, and $N$ = total words in the reference text.
    """)

    col1, col2 = st.columns(2)

    with col1:
        reference_text = st.text_area(
            "Reference Transcript (Ground Truth)",
            value="good morning everyone welcome to today's lecture",
            height=130
        )

    with col2:
        recognized_text = st.text_area(
            "Recognized Transcript (Model Output)",
            value=st.session_state["latest_transcript"] if st.session_state["latest_transcript"] else "good morning everyone welcome to the lecture",
            height=130
        )

    if st.button("Calculate WER"):

        if not reference_text.strip() or not recognized_text.strip():
            st.warning("Both reference and recognized text are required.")
        elif not JIWER_AVAILABLE:
            st.error("`jiwer` is not installed. Run `pip install jiwer` to compute WER.")
        else:
            score = wer(reference_text.strip().lower(), recognized_text.strip().lower())
            accuracy_est = max(0.0, (1.0 - score) * 100)

            st.success("WER evaluation completed!")

            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Word Error Rate (WER)", f"{score:.3f} ({score * 100:.1f}%)")
            with m2:
                st.metric("Word Accuracy", f"{accuracy_est:.1f}%")
            with m3:
                st.metric("Reference Word Count", len(reference_text.strip().split()))

            fig, ax = plt.subplots(figsize=(6, 3))
            ax.bar(["Word Accuracy (%)", "Word Error Rate (%)"], [accuracy_est, score * 100], color=["#22c55e", "#ef4444"])
            ax.set_ylim(0, 100)
            ax.set_title("Transcription Accuracy vs. Error Rate")
            st.pyplot(fig)

# STEP 4: LIVE TRANSCRIPTION DEMO (BROWSER-COMPATIBLE)

elif menu == "🎙️ Step 4: Live Transcription Demo":

    st.markdown("<br>", unsafe_allow_html=True)
    st.title("🎙️ Live Lecture Transcription Demo")

    st.write("""
    Record directly using your browser microphone below (or upload a lecture audio clip) to transcribe with **Faster-Whisper**.
    """)

    with st.expander("⚙️ Audio & Model Settings", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            selected_lang = st.selectbox("Language", ["en", "id", "auto"], index=0)
            lang_arg = None if selected_lang == "auto" else selected_lang
        with c2:
            append_mode = st.checkbox("Append new recordings to existing transcript", value=True)

    tab_mic, tab_upload = st.tabs(["🎙️ Browser Microphone", "📁 Upload Audio File"])

    audio_source_bytes = None

    with tab_mic:
        recorded_audio = st.audio_input("Click the microphone icon to start and stop speaking")
        if recorded_audio is not None:
            audio_source_bytes = recorded_audio.getvalue()

    with tab_upload:
        uploaded_audio = st.file_uploader("Upload a WAV, MP3, or OGG audio file", type=["wav", "mp3", "ogg", "flac"])
        if uploaded_audio is not None:
            audio_source_bytes = uploaded_audio.getvalue()

    if st.button("🚀 Transcribe Audio"):
        if audio_source_bytes is None:
            st.warning("Please record audio with the microphone or upload an audio file first.")
        elif not WHISPER_AVAILABLE:
            st.error("`faster-whisper` is not installed in this environment.")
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
                    st.session_state["last_audio_bytes"] = array_to_wav_bytes(audio_array)
                    st.session_state["status_message"] = f"Completed | Detected language: {info.language}"

                    if new_text:
                        if append_mode and st.session_state["latest_transcript"]:
                            st.session_state["latest_transcript"] += " " + new_text
                        else:
                            st.session_state["latest_transcript"] = new_text
                    else:
                        st.info("No speech detected in the audio clip (filtered by VAD).")

                except Exception as exc:
                    st.session_state["status_message"] = f"Recognition error: {exc}"

    st.write("")

    # Status & Latency Cards
    stat_col1, stat_col2 = st.columns(2)

    with stat_col1:
        st.markdown(
            f"""
            <div class="status-box">
                <b>Status:</b> {st.session_state["status_message"]}
            </div>
            """,
            unsafe_allow_html=True
        )

    with stat_col2:
        latency_str = (
            f"{st.session_state['latest_latency']:.2f} seconds"
            if st.session_state["latest_latency"] is not None
            else "—"
        )
        st.markdown(
            f"""
            <div class="status-box">
                <b>Latest inference time:</b> {latency_str}
            </div>
            """,
            unsafe_allow_html=True
        )

    # Live Transcript Output
    transcript_text = st.text_area(
        "Live Transcript",
        value=st.session_state["latest_transcript"],
        height=300,
        placeholder="Your live lecture transcription will appear here..."
    )
    st.session_state["latest_transcript"] = transcript_text

    # Action & Download Buttons
    dl_col1, dl_col2, dl_col3 = st.columns(3)

    with dl_col1:
        if st.session_state["latest_transcript"]:
            st.download_button(
                label="⬇️ Download Transcript (.txt)",
                data=st.session_state["latest_transcript"],
                file_name=f"lecture_transcript_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )

    with dl_col2:
        if st.session_state["last_audio_bytes"]:
            st.download_button(
                label="⬇️ Download Audio (16kHz .wav)",
                data=st.session_state["last_audio_bytes"],
                file_name=f"lecture_recording_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav",
                mime="audio/wav"
            )

    with dl_col3:
        if st.button("🗑️ Clear Transcript"):
            st.session_state["latest_transcript"] = ""
            st.session_state["latest_latency"] = None
            st.session_state["last_audio_bytes"] = None
            st.session_state["status_message"] = "Cleared."
            st.rerun()
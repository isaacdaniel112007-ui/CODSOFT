"""
Streamlit web dashboard for the AI Image Caption Generator.

Run from the project root directory:
    streamlit run app.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
import streamlit.components.v1 as components
import torch

import config
from utils.caption_generator import (
    CaptionGeneratorService,
    CaptionPrediction,
    check_artifacts_status,
    format_caption_download_text,
)
from utils.image_processing import ImageValidationError, validate_and_load_image


# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Image Caption Generator",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Dark Modern Styling
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

.stApp {
    background: radial-gradient(circle at 12% 10%, rgba(99, 102, 241, 0.14), transparent 36%),
                radial-gradient(circle at 88% 15%, rgba(14, 165, 233, 0.12), transparent 34%),
                #0B0F19;
    color: #F3F4F6;
}

/* Hero header */
.hero-container {
    background: linear-gradient(135deg, rgba(17, 24, 39, 0.92), rgba(30, 41, 59, 0.78));
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 18px;
    padding: 1.75rem 2rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 20px 40px -24px rgba(0, 0, 0, 0.75);
    animation: fadeInSlide 0.45s ease-out;
}

.hero-badge {
    display: inline-block;
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    background: rgba(99, 102, 241, 0.18);
    border: 1px solid rgba(129, 140, 248, 0.4);
    color: #C7D2FE;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 0.75rem;
}

.hero-title {
    margin: 0;
    font-size: clamp(1.75rem, 3vw, 2.5rem);
    font-weight: 800;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #F9FAFB 0%, #A5B4FC 55%, #38BDF8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-subtitle {
    margin: 0.45rem 0 0 0;
    color: #9CA3AF;
    font-size: 1.02rem;
    line-height: 1.5;
}

/* Glass cards */
.glass-card {
    background: rgba(17, 24, 39, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 16px;
    padding: 1.25rem 1.4rem;
    margin-bottom: 1rem;
    transition: border-color 0.2s ease, transform 0.2s ease;
}

.glass-card:hover {
    border-color: rgba(129, 140, 248, 0.35);
}

.caption-result-card {
    background: linear-gradient(145deg, rgba(30, 41, 59, 0.92), rgba(17, 24, 39, 0.96));
    border: 1px solid rgba(99, 102, 241, 0.45);
    border-radius: 16px;
    padding: 1.4rem 1.5rem;
    margin: 0.75rem 0 1rem 0;
    box-shadow: 0 12px 30px -14px rgba(99, 102, 241, 0.35);
    animation: fadeInSlide 0.35s ease-out;
}

.caption-label {
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #818CF8;
    margin-bottom: 0.5rem;
}

.caption-text {
    font-size: 1.28rem;
    font-weight: 600;
    line-height: 1.55;
    color: #F9FAFB;
    margin: 0;
}

.caption-meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem;
    margin-top: 0.9rem;
}

.meta-pill {
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 999px;
    padding: 0.24rem 0.7rem;
    font-size: 0.78rem;
    color: #CBD5E1;
}

.pipeline-box {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
    margin-top: 0.6rem;
}

.pipeline-step {
    background: rgba(30, 41, 59, 0.9);
    border: 1px solid rgba(129, 140, 248, 0.28);
    border-radius: 10px;
    padding: 0.42rem 0.75rem;
    font-size: 0.84rem;
    font-weight: 500;
    color: #E2E8F0;
}

.pipeline-arrow {
    color: #6366F1;
    font-weight: 700;
}

.history-item {
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 12px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.65rem;
}

/* Upload area styling */
[data-testid="stFileUploader"] section {
    background: rgba(17, 24, 39, 0.72);
    border: 1.5px dashed rgba(99, 102, 241, 0.45);
    border-radius: 14px;
    padding: 1.1rem;
    transition: border-color 0.2s ease, background 0.2s ease;
}

[data-testid="stFileUploader"] section:hover {
    border-color: #818CF8;
    background: rgba(30, 41, 59, 0.65);
}

/* Primary button polish */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6366F1, #4F46E5);
    border: none;
    border-radius: 10px;
    font-weight: 600;
    transition: transform 0.15s ease, box-shadow 0.2s ease;
}

.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 20px -6px rgba(99, 102, 241, 0.6);
}

@keyframes fadeInSlide {
    from {
        opacity: 0;
        transform: translateY(6px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Model Loading
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading ResNet50 + LSTM Captioning Model...")
def load_caption_service(
    checkpoint_path_str: str,
    vocab_path_str: str,
) -> Tuple[Optional[CaptionGeneratorService], str]:
    """
    Load the trained caption generator once per server session.

    Returns `(service, status_message)` without masking real missing-artifact errors.
    """
    ckpt_path = Path(checkpoint_path_str)
    vocab_path = Path(vocab_path_str)
    available, status_msg = check_artifacts_status(ckpt_path, vocab_path)
    if not available:
        return None, status_msg

    try:
        service = CaptionGeneratorService(
            checkpoint_path=ckpt_path,
            vocab_path=vocab_path,
            device=config.DEVICE,
        )
        return service, "Model ready for inference."
    except Exception as exc:
        return None, f"Failed to load trained model: {exc}"


# ---------------------------------------------------------------------------
# Session State Helpers
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    if "caption_history" not in st.session_state:
        st.session_state["caption_history"] = []
    if "current_prediction" not in st.session_state:
        st.session_state["current_prediction"] = None
    if "current_image_hash" not in st.session_state:
        st.session_state["current_image_hash"] = None


def compute_image_hash(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes).hexdigest()[:16]


def render_copy_button(caption_text: str) -> None:
    """Render an interactive client-side Copy Caption button."""
    escaped = json.dumps(caption_text)
    html_code = f"""
    <div style="display:flex;align-items:center;">
      <button id="copy-btn" onclick="copyCaption()" style="
        width:100%;
        padding:0.55rem 0.9rem;
        border-radius:10px;
        border:1px solid rgba(148,163,184,0.28);
        background:#1E293B;
        color:#F8FAFC;
        font-family:Inter,sans-serif;
        font-size:0.88rem;
        font-weight:600;
        cursor:pointer;
        transition:all 0.2s ease;">
        Copy Caption
      </button>
    </div>
    <script>
      async function copyCaption() {{
        const text = {escaped};
        const btn = document.getElementById('copy-btn');
        try {{
          await navigator.clipboard.writeText(text);
          btn.innerText = 'Copied to Clipboard';
          btn.style.background = '#065F46';
          btn.style.borderColor = '#34D399';
          setTimeout(() => {{
            btn.innerText = 'Copy Caption';
            btn.style.background = '#1E293B';
            btn.style.borderColor = 'rgba(148,163,184,0.28)';
          }}, 2000);
        }} catch (err) {{
          btn.innerText = 'Copy Failed (Use Code Box)';
        }}
      }}
    </script>
    """
    components.html(html_code, height=48)


def list_sample_images() -> List[Path]:
    if not config.SAMPLE_IMAGES_DIR.is_dir():
        return []
    return sorted(
        [
            p
            for p in config.SAMPLE_IMAGES_DIR.iterdir()
            if p.is_file()
            and p.suffix.lower().lstrip(".") in config.ALLOWED_IMAGE_EXTENSIONS
        ]
    )


def add_to_history(
    filename: str,
    prediction: CaptionPrediction,
    diagnostics: Dict[str, Any],
) -> None:
    history: List[Dict[str, Any]] = st.session_state["caption_history"]
    entry = {
        "filename": filename,
        "caption": prediction.caption,
        "strategy": prediction.strategy,
        "inference_time_ms": prediction.inference_time_ms,
        "timestamp": prediction.timestamp,
        "resolution": f"{diagnostics.get('width', '?')}x{diagnostics.get('height', '?')}",
    }
    history.insert(0, entry)
    # Keep the 15 most recent captions in session memory
    st.session_state["caption_history"] = history[:15]


# ---------------------------------------------------------------------------
# Sidebar Controls & System Diagnostics
# ---------------------------------------------------------------------------
def render_sidebar(
    service: Optional[CaptionGeneratorService],
    model_status_msg: str,
) -> Tuple[str, float, int]:
    with st.sidebar:
        st.markdown("### Inference Settings")
        decoding_label = st.radio(
            "Decoding Strategy",
            options=[
                "Greedy Decoding (Recommended)",
                "Top-K Sampling (Variations)",
            ],
            help=(
                "Greedy decoding picks the highest-probability word at each step "
                "(deterministic). Top-K sampling introduces controlled variety when "
                "regenerating captions."
            ),
        )

        if decoding_label.startswith("Greedy"):
            strategy = "greedy"
            temperature = 1.0
            top_k = 0
        else:
            strategy = "sample"
            temperature = st.slider(
                "Sampling Temperature",
                min_value=0.3,
                max_value=1.5,
                value=0.8,
                step=0.1,
                help="Lower values are more conservative; higher values add diversity.",
            )
            top_k = st.slider(
                "Top-K Candidates",
                min_value=3,
                max_value=30,
                value=10,
                step=1,
            )

        st.divider()
        st.markdown("### Runtime & Model Status")
        device_label = (
            f"CUDA GPU ({torch.cuda.get_device_name(0)})"
            if torch.cuda.is_available()
            else "CPU"
        )
        st.caption(f"**Compute Device:** {device_label}")

        if service is not None:
            st.success("Trained model loaded")
            epoch = service.metadata.get("epoch")
            metrics = service.metadata.get("metrics", {})
            st.caption(f"**Vocabulary Size:** {len(service.vocab):,} tokens")
            if epoch is not None:
                st.caption(f"**Checkpoint Epoch:** {epoch}")
            if "val_bleu_4" in metrics:
                st.caption(f"**Val BLEU-4:** {metrics['val_bleu_4']:.4f}")
            if "val_bleu_1" in metrics:
                st.caption(f"**Val BLEU-1:** {metrics['val_bleu_1']:.4f}")
        else:
            st.warning("Trained checkpoint not found")
            st.caption(model_status_msg)
            if st.button("Retry Loading Model", use_container_width=True):
                load_caption_service.clear()
                st.rerun()

        st.divider()
        st.markdown("### Quick Commands")
        st.code("python -m training.train", language="bash")
        st.code("python -m training.evaluate", language="bash")

    return strategy, temperature, top_k


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
def main() -> None:
    init_session_state()

    service, model_status_msg = load_caption_service(
        str(config.MODEL_CHECKPOINT_PATH),
        str(config.VOCAB_PATH),
    )

    strategy, temperature, top_k = render_sidebar(service, model_status_msg)

    # Hero Section
    st.markdown(
        """
        <div class="hero-container">
            <div class="hero-badge">Computer Vision + NLP • ResNet50 + LSTM</div>
            <h1 class="hero-title">AI Image Caption Generator</h1>
            <p class="hero-subtitle">
                Transform images into meaningful descriptions using Artificial Intelligence.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if service is None:
        st.warning(
            "**Trained model checkpoint not found.** Inference is disabled until you "
            "train the LSTM decoder on the Flickr8k dataset so that only genuine model "
            "predictions are shown.\n\n"
            "1. Download Flickr8k into `data/flickr8k/` (`Images/` + `captions.txt`).\n"
            "2. Run `python -m training.train` in PowerShell.\n"
            "3. Click **Retry Loading Model** in the sidebar once training completes."
        )

    col_left, col_right = st.columns([1.05, 1.0], gap="large")

    loaded_image = None
    diagnostics: Dict[str, Any] = {}
    source_bytes: Optional[bytes] = None
    source_name: str = ""

    # -----------------------------------------------------------------------
    # Left Column: Image Upload & Preview
    # -----------------------------------------------------------------------
    with col_left:
        st.markdown("### 1. Upload Image")
        uploaded_file = st.file_uploader(
            "Choose a JPG, JPEG, or PNG image (max 15 MB)",
            type=list(config.ALLOWED_IMAGE_EXTENSIONS),
            accept_multiple_files=False,
        )

        sample_files = list_sample_images()
        selected_sample: Optional[Path] = None
        if sample_files:
            sample_options = ["None"] + [p.name for p in sample_files]
            choice = st.selectbox("Or select a sample image:", options=sample_options)
            if choice != "None":
                selected_sample = config.SAMPLE_IMAGES_DIR / choice

        if uploaded_file is not None:
            source_bytes = uploaded_file.getvalue()
            source_name = uploaded_file.name
        elif selected_sample is not None:
            source_bytes = selected_sample.read_bytes()
            source_name = selected_sample.name

        if source_bytes is not None:
            try:
                loaded_image, diagnostics = validate_and_load_image(
                    source_bytes,
                    filename=source_name,
                )
                img_hash = compute_image_hash(source_bytes)
                if st.session_state["current_image_hash"] != img_hash:
                    st.session_state["current_image_hash"] = img_hash
                    st.session_state["current_prediction"] = None

                st.image(
                    loaded_image,
                    caption=f"Preview: {diagnostics['filename']}",
                    use_container_width=True,
                )

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Width", f"{diagnostics['width']} px")
                m2.metric("Height", f"{diagnostics['height']} px")
                m3.metric("File Size", f"{diagnostics['file_size_kb']} KB")
                m4.metric("Sharpness", f"{diagnostics['sharpness_score']}")
            except ImageValidationError as exc:
                st.error(f"Image validation failed: {exc}")
                loaded_image = None
        else:
            st.markdown(
                """
                <div class="glass-card">
                    <strong>No image selected yet.</strong><br/>
                    <span style="color:#9CA3AF; font-size:0.92rem;">
                        Upload a JPG, JPEG, or PNG photo above to inspect visual diagnostics
                        and generate an AI caption.
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # -----------------------------------------------------------------------
    # Right Column: AI Caption Generation, Actions & Management
    # -----------------------------------------------------------------------
    with col_right:
        st.markdown("### 2. Generate & Manage Caption")

        btn_col1, btn_col2 = st.columns(2)
        can_generate = loaded_image is not None and service is not None
        has_existing = st.session_state["current_prediction"] is not None

        generate_clicked = btn_col1.button(
            "Generate Caption",
            type="primary",
            disabled=not can_generate,
            use_container_width=True,
        )
        regenerate_clicked = btn_col2.button(
            "Regenerate Caption",
            disabled=not (can_generate and has_existing),
            use_container_width=True,
        )

        if (generate_clicked or regenerate_clicked) and loaded_image is not None and service is not None:
            try:
                with st.spinner("Extracting ResNet50 features & decoding caption via LSTM..."):
                    prediction = service.predict(
                        pil_image=loaded_image,
                        strategy=strategy,
                        temperature=temperature,
                        top_k=top_k,
                    )
                st.session_state["current_prediction"] = prediction
                add_to_history(diagnostics["filename"], prediction, diagnostics)
                st.success("Caption generated successfully!")
                if regenerate_clicked and strategy == "greedy":
                    st.info(
                        "Greedy decoding is deterministic for a given image. Switch to "
                        "**Top-K Sampling** in the sidebar to explore alternative phrasings."
                    )
            except Exception as exc:
                st.error(f"Caption generation failed: {exc}")

        current_pred: Optional[CaptionPrediction] = st.session_state.get(
            "current_prediction"
        )
        if current_pred is not None:
            st.markdown(
                f"""
                <div class="caption-result-card">
                    <div class="caption-label">AI-Generated Description</div>
                    <p class="caption-text">{current_pred.caption}</p>
                    <div class="caption-meta-row">
                        <span class="meta-pill">Strategy: {current_pred.strategy}</span>
                        <span class="meta-pill">Latency: {current_pred.inference_time_ms:.1f} ms</span>
                        <span class="meta-pill">Device: {current_pred.device}</span>
                        <span class="meta-pill">Time: {current_pred.timestamp}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Easy copy + .txt download
            act_col1, act_col2 = st.columns(2)
            with act_col1:
                render_copy_button(current_pred.caption)
            with act_col2:
                download_content = format_caption_download_text(
                    filename=diagnostics.get("filename", "image"),
                    prediction=current_pred,
                    diagnostics=diagnostics,
                )
                base_stem = Path(diagnostics.get("filename", "caption")).stem
                st.download_button(
                    label="Download (.txt)",
                    data=download_content,
                    file_name=f"{base_stem}_caption.txt",
                    mime="text/plain",
                    use_container_width=True,
                )

            with st.expander("Plain-text caption (backup copy box)"):
                st.code(current_pred.caption, language=None)
        else:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="caption-label">Caption Output</div>
                    <span style="color:#9CA3AF; font-size:0.94rem;">
                        Your AI-generated natural-language caption will appear here after
                        uploading an image and clicking <strong>Generate Caption</strong>.
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # -----------------------------------------------------------------------
    # Session Caption History
    # -----------------------------------------------------------------------
    st.divider()
    hist_header_col, hist_clear_col = st.columns([4, 1])
    with hist_header_col:
        st.markdown("### 3. Recent Caption History (Session)")
    with hist_clear_col:
        if st.session_state["caption_history"]:
            if st.button("Clear History", use_container_width=True):
                st.session_state["caption_history"] = []
                st.rerun()

    history_items: List[Dict[str, Any]] = st.session_state["caption_history"]
    if history_items:
        for idx, item in enumerate(history_items, start=1):
            st.markdown(
                f"""
                <div class="history-item">
                    <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.35rem;">
                        <strong style="color:#A5B4FC;">#{idx} • {item['filename']}</strong>
                        <span style="color:#9CA3AF; font-size:0.82rem;">
                            {item['resolution']} • {item['strategy']} • {item['inference_time_ms']:.1f} ms • {item['timestamp']}
                        </span>
                    </div>
                    <div style="color:#F3F4F6; font-size:0.98rem;">{item['caption']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.caption("No captions generated during this session yet.")

    # -----------------------------------------------------------------------
    # About the AI Model
    # -----------------------------------------------------------------------
    st.divider()
    st.markdown("### 4. About the AI Model")
    about_col1, about_col2 = st.columns([1.3, 1.0], gap="large")

    with about_col1:
        st.markdown(
            """
            <div class="glass-card">
                <strong>Encoder–Decoder Architecture</strong>
                <p style="color:#9CA3AF; font-size:0.92rem; margin-top:0.4rem;">
                    This system combines a Convolutional Neural Network (CNN) for visual
                    understanding with a Recurrent Neural Network (RNN) for sequential language modeling:
                </p>
                <div class="pipeline-box">
                    <span class="pipeline-step">Input Image</span>
                    <span class="pipeline-arrow">→</span>
                    <span class="pipeline-step">Preprocessing (224×224)</span>
                    <span class="pipeline-arrow">→</span>
                    <span class="pipeline-step">Pretrained ResNet50 (2048-D)</span>
                    <span class="pipeline-arrow">→</span>
                    <span class="pipeline-step">LSTM Decoder</span>
                    <span class="pipeline-arrow">→</span>
                    <span class="pipeline-step">Generated Caption</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with about_col2:
        st.markdown(
            f"""
            <div class="glass-card">
                <strong>Technical Specifications</strong>
                <ul style="color:#CBD5E1; font-size:0.9rem; margin:0.5rem 0 0 1.1rem; padding:0;">
                    <li><strong>Visual Backbone:</strong> ResNet50 (ImageNet, FC removed → 2048-D)</li>
                    <li><strong>Sequence Model:</strong> Embedding ({config.EMBED_SIZE}-D) + LSTM ({config.HIDDEN_SIZE} hidden units)</li>
                    <li><strong>Dataset:</strong> Flickr8k (~8,000 images, 5 captions/image)</li>
                    <li><strong>Evaluation Metric:</strong> Corpus BLEU-1 through BLEU-4</li>
                    <li><strong>Special Tokens:</strong> <code>&lt;pad&gt;</code>, <code>&lt;start&gt;</code>, <code>&lt;end&gt;</code>, <code>&lt;unk&gt;</code></li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()

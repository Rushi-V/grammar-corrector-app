import streamlit as st
import torch
import torch.nn.functional as F
from transformers import T5Tokenizer, T5ForConditionalGeneration
import nltk
import difflib
nltk.download('punkt_tab', quiet=True)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Grammar Corrector",
    page_icon="✍️",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,300;1,9..144,300&family=IBM+Plex+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Mono', monospace;
    background-color: #F5F0E8;
    color: #1A1A1A;
}

#MainMenu, footer, header { visibility: hidden; }

h1 {
    font-family: 'Fraunces', serif;
    font-size: 2.8rem !important;
    font-weight: 300 !important;
    font-style: italic;
    color: #1A1A1A;
    letter-spacing: -0.02em;
    margin-bottom: 0 !important;
}

.subtitle {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    color: #888;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-top: 0;
    margin-bottom: 2rem;
}

.stTextArea textarea {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.95rem !important;
    background-color: #FFFDF7 !important;
    border: 1.5px solid #D4C9B0 !important;
    border-radius: 4px !important;
    color: #1A1A1A !important;
    padding: 14px !important;
    transition: border-color 0.2s;
}
.stTextArea textarea:focus {
    border-color: #1A1A1A !important;
    box-shadow: none !important;
}

.stButton > button {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    background-color: #1A1A1A !important;
    color: #F5F0E8 !important;
    border: none !important;
    border-radius: 3px !important;
    padding: 0.6rem 2rem !important;
    transition: opacity 0.2s;
}
.stButton > button:hover {
    opacity: 0.75 !important;
}

.diff-box {
    background-color: #FFFDF7;
    border: 1.5px solid #1A1A1A;
    border-radius: 4px;
    padding: 16px 18px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.92rem;
    color: #1A1A1A;
    min-height: 80px;
    line-height: 1.8;
    white-space: pre-wrap;
    word-break: break-word;
}

.diff-box-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #888;
    margin-bottom: 6px;
}

.removed {
    background-color: #FFD9D9;
    color: #8B0000;
    border-radius: 3px;
    padding: 1px 3px;
    text-decoration: line-through;
}

.added {
    background-color: #C8F0C8;
    color: #1A5C1A;
    border-radius: 3px;
    padding: 1px 3px;
    font-weight: 500;
}

.confidence-bar-wrap {
    margin-top: 1.2rem;
    margin-bottom: 0.25rem;
}

.confidence-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #555;
    margin-bottom: 6px;
}

.confidence-bar-bg {
    background-color: #E0D9CC;
    border-radius: 3px;
    height: 8px;
    width: 100%;
}

.confidence-bar-fill {
    height: 8px;
    border-radius: 3px;
}

hr { border-color: #D4C9B0; margin: 1.5rem 0; }
.stSpinner > div { border-top-color: #1A1A1A !important; }
.stAlert {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.82rem !important;
    border-radius: 4px !important;
}
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("<h1>Grammar Corrector</h1>", unsafe_allow_html=True)
st.markdown('<p class="subtitle">T5-powered · change highlighting · confidence scores</p>', unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Settings")

    model_path = st.text_input(
        "Model path or HF hub ID",
        value="vennify/t5-base-grammar-correction",
        help="Path to your fine-tuned model directory, or a Hugging Face model ID.",
    )

    num_beams = st.slider("Beam search width", min_value=1, max_value=8, value=4)
    max_length = st.slider("Max output tokens", min_value=32, max_value=256, value=64)

    st.markdown("---")
    st.markdown(
        "<small style='color:#888;font-family:IBM Plex Mono,monospace'>Model is cached after first load.</small>",
        unsafe_allow_html=True,
    )

# ── Model loading ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model(path: str):
    tokenizer = T5Tokenizer.from_pretrained(path)
    model = T5ForConditionalGeneration.from_pretrained(path)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    return tokenizer, model

with st.spinner("Loading model…"):
    try:
        tokenizer, model = load_model(model_path)
        device = next(model.parameters()).device
        st.success(f"Model loaded · running on **{device}**")
    except Exception as e:
        st.error(f"Could not load model from `{model_path}`: {e}")
        st.stop()

# ── Inference ─────────────────────────────────────────────────────────────────
def correct_with_confidence(text: str, beams: int, max_len: int):
    """Returns (corrected_text, confidence_0_to_1)."""
    input_text = "grammar: " + text.strip()
    enc = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=128)
    input_ids = enc.input_ids.to(device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_length=max_len,
            num_beams=beams,
            early_stopping=True,
            output_scores=True,
            return_dict_in_generate=True,
        )

    result = tokenizer.decode(outputs.sequences[0], skip_special_tokens=True)

    # Strip leaked prefix
    for prefix in ["grammar:", "fix grammar:", "fix grammar"]:
        if result.lower().startswith(prefix):
            result = result[len(prefix):].strip()

    # Mean token probability as confidence (first beam only)
    token_probs = [
        F.softmax(s, dim=-1)[0].max().item()
        for s in outputs.scores
    ]
    confidence = sum(token_probs) / len(token_probs) if token_probs else 0.0

    return result, confidence


def correct_paragraph(text: str, beams: int, max_len: int):
    """Returns list of (original, corrected, confidence) per sentence."""
    sentences = nltk.sent_tokenize(text.strip())
    return [
        (s, *correct_with_confidence(s, beams, max_len))
        for s in sentences
    ]


# ── Diff helpers ──────────────────────────────────────────────────────────────
def build_diff_html(original: str, corrected: str):
    """Returns (original_html, corrected_html) with inline word-level highlights."""
    orig_words = original.split()
    corr_words = corrected.split()
    matcher = difflib.SequenceMatcher(None, orig_words, corr_words)

    orig_html, corr_html = [], []

    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            chunk = " ".join(orig_words[i1:i2])
            orig_html.append(chunk)
            corr_html.append(chunk)
        elif op == "replace":
            orig_html.append(" ".join(f'<span class="removed">{w}</span>' for w in orig_words[i1:i2]))
            corr_html.append(" ".join(f'<span class="added">{w}</span>' for w in corr_words[j1:j2]))
        elif op == "delete":
            orig_html.append(" ".join(f'<span class="removed">{w}</span>' for w in orig_words[i1:i2]))
        elif op == "insert":
            corr_html.append(" ".join(f'<span class="added">{w}</span>' for w in corr_words[j1:j2]))

    return " ".join(orig_html), " ".join(corr_html)


def confidence_color(conf: float) -> str:
    if conf >= 0.80:
        return "#4CAF50"
    elif conf >= 0.55:
        return "#FF9800"
    return "#F44336"


def confidence_label(conf: float) -> str:
    if conf >= 0.80:
        return "High confidence"
    elif conf >= 0.55:
        return "Medium — worth reviewing"
    return "Low — review carefully"


# ── Result renderer ───────────────────────────────────────────────────────────
def render_results(sentence_results: list, copy_key: str = "copy_output"):
    full_orig = " ".join(o for o, _, __ in sentence_results)
    full_corr = " ".join(c for _, c, __ in sentence_results)
    avg_conf  = sum(conf for _, __, conf in sentence_results) / len(sentence_results)

    orig_html, corr_html = build_diff_html(full_orig, full_corr)

    # Side-by-side diff
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="diff-box-label">Original</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="diff-box">{orig_html}</div>', unsafe_allow_html=True)
    with col_b:
        st.markdown('<div class="diff-box-label">Corrected</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="diff-box">{corr_html}</div>', unsafe_allow_html=True)

    # Confidence bar
    pct = int(avg_conf * 100)
    st.markdown(f"""
    <div class="confidence-bar-wrap">
        <div class="confidence-label">Confidence · {pct}% — {confidence_label(avg_conf)}</div>
        <div class="confidence-bar-bg">
            <div class="confidence-bar-fill" style="width:{pct}%;background-color:{confidence_color(avg_conf)};"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Word / char counts + copy area
    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    count_col, _ = st.columns([3, 3])
    with count_col:
        st.markdown(
            f"<small style='font-family:IBM Plex Mono,monospace;color:#888;'>"
            f"Before: {len(full_orig.split())}w · {len(full_orig)}c"
            f"&nbsp;&nbsp;→&nbsp;&nbsp;"
            f"After: {len(full_corr.split())}w · {len(full_corr)}c</small>",
            unsafe_allow_html=True,
        )

    with st.expander("Copy corrected text"):
        st.text_area("", value=full_corr, height=100,
                     key=copy_key, label_visibility="collapsed")

    return full_corr


# ── Main UI ───────────────────────────────────────────────────────────────────
st.markdown("---")

if "input_text" not in st.session_state:
    st.session_state["input_text"] = ""

input_text = st.text_area(
    "Input — sentence or paragraph",
    placeholder="he go to school yesterday and seen his friends there",
    height=140,
    value=st.session_state["input_text"],
)

col1, col2, col3, _ = st.columns([1, 1, 2, 2])
with col1:
    run = st.button("Correct")
with col2:
    clear = st.button("Clear")
with col3:
    st.markdown(
        f"<small style='font-family:IBM Plex Mono,monospace;color:#888;line-height:3'>"
        f"{len(input_text.split())} words · {len(input_text)} chars</small>",
        unsafe_allow_html=True,
    )

if clear:
    st.session_state["input_text"] = ""
    st.rerun()

if run:
    if not input_text.strip():
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Correcting…"):
            sentence_results = correct_paragraph(input_text, num_beams, max_length)

        no_change = all(o.strip().lower() == c.strip().lower() for o, c, _ in sentence_results)
        if no_change:
            st.caption("No changes — input may already be correct.")
        else:
            render_results(sentence_results, copy_key="copy_main")

# ── File upload ───────────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("Correct a text file (.txt)"):
    uploaded_file = st.file_uploader("Upload a .txt file", type=["txt"])

    if uploaded_file is not None:
        raw_text = uploaded_file.read().decode("utf-8")
        st.text_area("File contents", value=raw_text, height=150,
                     disabled=True, key="file_preview")

        if st.button("Correct file"):
            with st.spinner("Correcting file…"):
                file_results = correct_paragraph(raw_text, num_beams, max_length)

            no_change = all(o.strip().lower() == c.strip().lower() for o, c, _ in file_results)
            if no_change:
                st.caption("No changes — file may already be correct.")
            else:
                full_corr = render_results(file_results, copy_key="copy_file")
                st.download_button(
                    "Download corrected .txt",
                    data=full_corr.encode("utf-8"),
                    file_name="corrected_" + uploaded_file.name,
                    mime="text/plain",
                )

# ── Batch mode ────────────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("Batch correction (one sentence per line)"):
    batch_input = st.text_area("Sentences", height=180, key="batch")
    if st.button("Run batch"):
        lines = [l for l in batch_input.splitlines() if l.strip()]
        if not lines:
            st.warning("No input found.")
        else:
            import pandas as pd
            corrected_lines, confidences = [], []
            bar = st.progress(0)
            for i, line in enumerate(lines):
                c, conf = correct_with_confidence(line, num_beams, max_length)
                corrected_lines.append(c)
                confidences.append(f"{int(conf * 100)}%")
                bar.progress((i + 1) / len(lines))

            df_out = pd.DataFrame({
                "input": lines,
                "corrected": corrected_lines,
                "confidence": confidences,
            })
            st.dataframe(df_out, use_container_width=True)

            csv = df_out.to_csv(index=False).encode()
            st.download_button(
                "Download CSV",
                data=csv,
                file_name="corrections.csv",
                mime="text/csv",
            )

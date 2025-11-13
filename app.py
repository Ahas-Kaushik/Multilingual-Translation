# app.py (fixed: session_state + robust saving)
import streamlit as st
import os
from datetime import datetime
import pathlib
import re
import sys

from multilingual_translator import translator

# compute project root reliably (folder containing this file)
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
LOG_DIR = PROJECT_ROOT / "data"
TXT_LOG_DIR = LOG_DIR / "txt_logs"
TXT_LOG_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="Multilingual Translation", layout="centered")

# Cache model loading so it isn't reloaded on every interaction
@st.cache_resource
def load_translator_once():
    translator.load()
    return translator

st.title("Multilingual Translation")

with st.sidebar:
    st.header("Settings")
    st.write("Local translation using mBART-50. Model loads once per session.")
    if st.button("Load / Warm model now"):
        with st.spinner("Loading model (first time may take a few minutes)..."):
            load_translator_once()
        st.success("Model is ready.")
    st.markdown("---")
    st.write("Project root (for logs):")
    st.code(str(PROJECT_ROOT))

# ensure session keys exist
if "translated" not in st.session_state:
    st.session_state.translated = ""
if "detected_code" not in st.session_state:
    st.session_state.detected_code = ""
if "input_text" not in st.session_state:
    st.session_state.input_text = ""

st.header("Enter a customer message in any language")
input_height = 180
text = st.text_area("Message", value=st.session_state.input_text, height=input_height)

col1, col2 = st.columns([1, 1])
with col1:
    translate_btn = st.button("Translate")
with col2:
    clear_btn = st.button("Clear")

# quality toggle (fast vs high quality)
quality = st.radio("Quality / Speed", options=["high", "fast"], index=1,
                   help="High = better quality (slower). Fast = quicker, lower quality.")

if clear_btn:
    # clear session state and UI
    st.session_state.translated = ""
    st.session_state.detected_code = ""
    st.session_state.input_text = ""
    st.experimental_rerun()

if translate_btn:
    if not text or not text.strip():
        st.warning("Please enter the customer's message first.")
    else:
        t = load_translator_once()
        with st.spinner("Translating..."):
            detected_code, translated = t.translate_to_english(text, quality=quality)
        # store in session state so Save can access it later
        st.session_state.translated = translated
        st.session_state.detected_code = detected_code
        st.session_state.input_text = text

# If we already have translation in session state, show it
if st.session_state.translated:
    # map detected code to a readable label (basic)
    det = st.session_state.detected_code or "unknown"
    # show detected language clearly
    st.subheader("Detected Language")
    st.text_input("Detected language", value=det, disabled=True)

    # show translated text in same-size box as input
    st.subheader("Translated to English")
    st.text_area("Translated text", value=st.session_state.translated, height=input_height)

    st.markdown("---")
    st.subheader("Save translation to .txt")
    notes = st.text_area("Optional notes (will be appended to the .txt file)", height=80)

    if st.button("Save Translation Log (.txt)"):
        # prepare filename using UTC timestamp + small slug
        safe_ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")

        def slugify(s, maxlen=40):
            s = (s or "").strip().lower()
            s = re.sub(r"\s+", "_", s)
            s = re.sub(r"[^a-z0-9_\-]", "", s)
            return s[:maxlen] if s else "message"

        prefix = slugify((st.session_state.input_text.splitlines()[0] if st.session_state.input_text else "message"))
        filename = f"{safe_ts}_{prefix}.txt"
        filepath = TXT_LOG_DIR / filename

        try:
            # ensure parent exists (should already)
            filepath.parent.mkdir(parents=True, exist_ok=True)
            with open(filepath, "w", encoding="utf-8") as f:
                f.write("=== Original Message ===\n")
                f.write((st.session_state.input_text or "") + "\n\n")
                f.write("=== Detected Language ===\n")
                f.write((st.session_state.detected_code or "") + "\n\n")
                f.write("=== Translated (English) ===\n")
                f.write((st.session_state.translated or "") + "\n\n")
                if notes and notes.strip():
                    f.write("=== Notes ===\n")
                    f.write(notes + "\n\n")
                f.write(f"Saved: {datetime.utcnow().isoformat()} UTC\n")
            st.success(f"Saved translation to `{filepath.as_posix()}`")
            # display directory contents count and newest file
            files = sorted([p for p in TXT_LOG_DIR.iterdir() if p.suffix == ".txt"], key=os.path.getmtime, reverse=True)
            st.info(f"Total .txt logs: {len(files)}")
            if files:
                st.write("Most recent file:")
                st.code(files[0].name)
        except Exception as e:
            st.error(f"Failed to save file: {e}")
            st.write("Attempted path:", str(filepath))
            st.write("Ensure the project folder is writable and not blocked by OneDrive or antivirus.")

st.markdown("---")
st.subheader("Translation logs (.txt)")

txt_files = sorted([f for f in os.listdir(TXT_LOG_DIR) if f.endswith(".txt")], reverse=True)
if not txt_files:
    st.info("No logs yet — use 'Save Translation Log (.txt)' to store translations.")
else:
    show_n = min(10, len(txt_files))
    st.write(f"Most recent {show_n} logs:")
    for fn in txt_files[:show_n]:
        full = TXT_LOG_DIR / fn
        st.write(fn)
        try:
            with open(full, "r", encoding="utf-8") as fh:
                preview = "".join(fh.readlines()[:20])
            st.code(preview)
            st.download_button(label=f"Download {fn}", data=open(full, "rb").read(), file_name=fn)
        except Exception as e:
            st.write(f"Could not read file {fn}: {e}")

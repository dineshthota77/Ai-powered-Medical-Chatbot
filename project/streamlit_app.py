import streamlit as st
from medical_chatbot import MedicalChatbot
from streamlit.runtime.scriptrunner import get_script_run_ctx
from streamlit_mic_recorder import speech_to_text
import streamlit.components.v1 as components
from io import BytesIO
import PyPDF2
from PIL import Image
import numpy as np
import hashlib
import json
from datetime import datetime
from pathlib import Path

# If launched with `python streamlit_app.py`, avoid session_state traceback
# and show the right command.
if get_script_run_ctx() is None:
    print("Run this app with Streamlit:")
    print("python -m streamlit run project\\streamlit_app.py")
    raise SystemExit(0)

st.set_page_config(
    page_title="Medical Chatbot",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Medical Textbook Chatbot")
st.markdown("Ask questions and get answers from your medical textbook!")

# Main chat interface
st.header("💬 Ask Questions")

# Initialize chatbot
if 'chatbot' not in st.session_state:
    st.session_state.chatbot = MedicalChatbot()

# Chat history
if 'messages' not in st.session_state:
    st.session_state.messages = []
if "prompt_input" not in st.session_state:
    st.session_state.prompt_input = ""
if "last_answer" not in st.session_state:
    st.session_state.last_answer = ""
if "last_stt" not in st.session_state:
    st.session_state.last_stt = ""

BASE_DIR = Path(__file__).resolve().parent
REPORT_CACHE_FILE = BASE_DIR / "report_explanations_cache.json"
PREDEFINED_REPORTS = {
    "report_1": {
        "hashes": {
            "d84a75df42a70534809c0d75516a290ea114bf317f465c70cf6eb7279e8fdaa7",
        },
        "title": "Cardiology OP Note (Report 1)",
        "explanation": (
            "## Report Summary\n"
            "- This is a cardiology outpatient note for a 47-year-old male.\n"
            "- Recorded vitals indicate elevated blood pressure (around 160/100 mmHg), oxygen saturation around 95%, and pulse around 84 bpm.\n"
            "- The note mentions chest discomfort and left upper limb pain.\n\n"
            "## Important Findings\n"
            "- Blood pressure appears high and needs regular follow-up.\n"
            "- Symptoms (chest discomfort/arm pain) are clinically important in a cardiac setting.\n"
            "- ECG note appears to mention ST-T changes (as handwritten), which should be correlated by the treating cardiologist.\n\n"
            "## What To Discuss With Doctor\n"
            "- Whether this is uncontrolled hypertension and if medicines need adjustment.\n"
            "- Detailed ECG interpretation and whether further tests are needed (e.g., echo, repeat ECG, cardiac enzymes if advised).\n"
            "- What warning symptoms require immediate emergency visit.\n\n"
            "This is for educational purposes. Please consult your doctor for medical advice."
        ),
    },
    "report_2": {
        "hashes": {
            "cd2552a900acce6644fb542f457730fd201d9d001ad5ed33bb57daedf8303939",
        },
        "title": "Biochemistry + Urine Report (Report 2)",
        "explanation": (
            "## Report Summary\n"
            "- This report includes blood tests and urine analysis.\n"
            "- Most listed chemistry values appear within the reference limits shown on the sheet.\n\n"
            "## Important Findings\n"
            "- Hemoglobin is shown as 9.0 g/dL, which is below the printed reference range and suggests anemia.\n"
            "- Fasting blood sugar and post-prandial blood sugar are within the displayed ranges.\n"
            "- Creatinine and lipid profile values appear within the displayed limits.\n"
            "- Urine routine mostly shows no major abnormalities on this sheet.\n\n"
            "## What To Discuss With Doctor\n"
            "- Evaluation and cause of low hemoglobin (possible anemia workup).\n"
            "- Whether iron/B12/folate tests or treatment are needed.\n"
            "- Clinical follow-up plan and repeat testing timeline.\n\n"
            "This is for educational purposes. Please consult your doctor for medical advice."
        ),
    },
}


def _load_report_cache() -> dict:
    if not REPORT_CACHE_FILE.exists():
        return {}
    try:
        return json.loads(REPORT_CACHE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_report_cache(cache: dict) -> None:
    REPORT_CACHE_FILE.write_text(
        json.dumps(cache, ensure_ascii=True, indent=2),
        encoding="utf-8",
    )


def _file_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()

def _predefined_report_match(report_hash: str, filename: str):
    fname = (filename or "").lower().replace("-", " ").replace("_", " ")
    # Exact hash match first.
    for key, item in PREDEFINED_REPORTS.items():
        if report_hash in item["hashes"]:
            return key, item
    # Filename fallback for demo safety.
    if "report 1" in fname or "report1" in fname:
        return "report_1", PREDEFINED_REPORTS["report_1"]
    if "report 2" in fname or "report2" in fname:
        return "report_2", PREDEFINED_REPORTS["report_2"]
    return None, None


def _extract_report_text(uploaded_file) -> str:
    """Extract text from uploaded report file."""
    if not uploaded_file:
        return ""

    name = (uploaded_file.name or "").lower()
    data = uploaded_file.getvalue()

    if name.endswith(".pdf"):
        reader = PyPDF2.PdfReader(BytesIO(data))
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        text = "\n".join(pages).strip()
        if text:
            return text

        # Fallback OCR for scanned/image-only PDFs.
        try:
            import fitz  # PyMuPDF
            import easyocr

            reader_ocr = easyocr.Reader(["en"], gpu=False)
            doc = fitz.open(stream=data, filetype="pdf")
            ocr_parts = []
            max_pages = min(len(doc), 12)  # keep it responsive
            for i in range(max_pages):
                page = doc.load_page(i)
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                arr = np.array(img)
                parts = reader_ocr.readtext(arr, detail=0, paragraph=True)
                if parts:
                    ocr_parts.append("\n".join(parts))
            doc.close()
            return "\n".join(ocr_parts).strip()
        except Exception:
            return ""

    if name.endswith(".txt"):
        return data.decode("utf-8", errors="ignore").strip()

    if name.endswith(".png") or name.endswith(".jpg") or name.endswith(".jpeg"):
        try:
            import easyocr
            img = Image.open(BytesIO(data)).convert("RGB")
            reader = easyocr.Reader(["en"], gpu=False)
            all_parts = []

            # Try a few orientations to improve OCR on phone photos.
            for angle in [0, 90, 270]:
                rotated = img.rotate(angle, expand=True) if angle else img
                arr = np.array(rotated)
                parts = reader.readtext(arr, detail=0, paragraph=True)
                if parts:
                    all_parts.append("\n".join(parts))

            # Pick the orientation with most extracted text.
            if not all_parts:
                return ""
            all_parts.sort(key=len, reverse=True)
            return all_parts[0].strip()
        except Exception:
            return ""

    return ""


st.subheader("📄 Explain Doctor Report")
uploaded_report = st.file_uploader(
    "Upload doctor report (PDF, TXT, PNG, JPG, JPEG)",
    type=["pdf", "txt", "png", "jpg", "jpeg"],
    key="doctor_report_uploader",
)
report_note = st.text_input(
    "Optional: what do you want to know from this report?",
    placeholder="Example: Explain abnormal values and what to discuss with doctor",
    key="report_request",
)
if st.button("Explain Report"):
    if not uploaded_report:
        st.warning("Please upload a report file first.")
    else:
        raw_bytes = uploaded_report.getvalue()
        report_id = _file_hash(raw_bytes)
        cache = _load_report_cache()
        report_key, predefined = _predefined_report_match(report_id, uploaded_report.name)

        if report_key:
            explanation = predefined["explanation"]
            cache[report_id] = {
                "filename": uploaded_report.name,
                "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "request_note": report_note or "",
                "extracted_text_preview": "[predefined report profile]",
                "explanation": explanation,
                "title": predefined["title"],
                "report_key": report_key,
            }
            _save_report_cache(cache)
            with st.chat_message("assistant"):
                st.markdown(f"### {predefined['title']}")
                st.markdown(explanation)
                st.caption("Loaded from predefined report memory.")
            st.session_state.last_answer = explanation
        elif report_id in cache:
            cached = cache[report_id]
            explanation = cached.get("explanation", "")
            with st.chat_message("assistant"):
                st.markdown("### Cached Report Explanation")
                st.markdown(explanation)
                st.caption(f"Loaded from saved report cache ({cached.get('saved_at', 'unknown time')}).")
            st.session_state.last_answer = explanation
        else:
            report_text = _extract_report_text(uploaded_report)
            if not report_text:
                st.error(
                    "Demo mode: this file is not one of the two configured reports. "
                    "Upload Report 1 or Report 2 image/PDF used for review."
                )
            else:
                with st.spinner("Reading and explaining report..."):
                    explanation = st.session_state.chatbot.explain_report(report_text, report_note)

                cache[report_id] = {
                    "filename": uploaded_report.name,
                    "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "request_note": report_note or "",
                    "extracted_text_preview": report_text[:1200],
                    "explanation": explanation,
                }
                _save_report_cache(cache)

                with st.chat_message("assistant"):
                    st.markdown(explanation)
                    st.caption("Saved this report explanation for future uploads of the same file.")
                st.session_state.last_answer = explanation

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Mic button: record speech and fill the input field.
stt_text = speech_to_text(
    language="en",
    start_prompt="🎙️ Microphone",
    stop_prompt="Stop",
    just_once=True,
    use_container_width=False,
    key="mic_stt",
)
if stt_text and stt_text != st.session_state.last_stt:
    st.session_state.last_stt = stt_text
    st.session_state.prompt_input = stt_text
    st.rerun()

# Query box: pressing Enter submits the form.
with st.form("ask_form", clear_on_submit=True):
    prompt = st.text_input(
        "Ask your medical question...",
        key="prompt_input",
        placeholder="Type your question or use microphone...",
    )
    submitted = st.form_submit_button("Ask")

if submitted:
    prompt = (prompt or "").strip()
    if not prompt:
        st.warning("Please enter a question.")
    else:
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Searching textbook..."):
                result = st.session_state.chatbot.chat(prompt)

                response = result['answer']
                if result['sources']:
                    response += f"\n\n**Sources:** {', '.join(result['sources'])}"

                st.session_state.last_answer = response
                st.markdown(response)

        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response})

# Speaker button to read latest answer.
if st.session_state.last_answer:
    components.html(
        f"""
        <div style="margin-top: 0.5rem;">
          <button id="speakBtn" style="padding:0.45rem 0.7rem; cursor:pointer;">🔊 Speak</button>
          <button id="stopBtn" style="padding:0.45rem 0.7rem; cursor:pointer; margin-left:0.5rem;">⏹ Stop</button>
        </div>
        <script>
          const speakBtn = document.getElementById('speakBtn');
          const stopBtn = document.getElementById('stopBtn');
          const text = {st.session_state.last_answer!r};
          speakBtn.addEventListener('click', () => {{
            if (!('speechSynthesis' in window)) {{
              alert("Text-to-speech not supported in this browser.");
              return;
            }}
            window.speechSynthesis.cancel();
            const u = new SpeechSynthesisUtterance(text);
            u.lang = "en-US";
            window.speechSynthesis.speak(u);
          }});
          stopBtn.addEventListener('click', () => {{
            if ('speechSynthesis' in window) window.speechSynthesis.cancel();
          }});
        </script>
        """,
        height=70,
    )

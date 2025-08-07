import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from gtts import gTTS
import os
import time
import tempfile

# Load environment variables
load_dotenv()

# Streamlit Page Config
st.set_page_config(page_title="AI Translator 🌍", page_icon="🌍", layout="wide")

# ====== Custom CSS ======
st.markdown("""
<style>
 body {
            background-color: #f5f7fa;
        }
        .main {
            background-color: #ffffff;
            padding: 20px;
            border-radius: 12px;
            box-shadow: 0 4px 8px rgba(0,0,0,0.05);
        }
        h1 {
            color: #2C3E50;
        }
        .stTextArea textarea {
            background-color: #f0f2f6;
        }
        .stButton button {
            background-color: #4CAF50;
            color: white;
            font-weight: bold;
            border-radius: 6px;
        }
        .stSelectbox {
            background-color: #f0f2f6;
        }
        .translated-text {
            background-color: #e8f5e9;
            padding: 15px;
            border-radius: 10px;
            font-size: 18px;
            color: #2e7d32;
        }   
</style>
""", unsafe_allow_html=True)

# App Title
st.markdown("<h1 style='text-align: center;'>🌍 AI Translator App</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Translate your text into 100+ languages using LLaMA3 and LangChain.</p>", unsafe_allow_html=True)
st.divider()

# Language list
languages = sorted([
    "Afrikaans", "Albanian", "Amharic", "Arabic", "Assamese", "Bengali", "Burmese", "Chinese (Simplified)",
    "Chinese (Traditional)", "Dutch", "English", "French", "German", "Gujarati", "Hindi", "Indonesian",
    "Italian", "Japanese", "Kannada", "Korean", "Malayalam", "Marathi", "Nepali", "Odia (Oriya)", "Persian",
    "Portuguese", "Punjabi", "Russian", "Spanish", "Swahili", "Tamil", "Telugu", "Thai", "Turkish", "Urdu",
    "Vietnamese", "Zulu"
])

# gTTS language code map
lang_code_map = {
    "Afrikaans": "af", "Albanian": "sq", "Amharic": "am", "Arabic": "ar", "Assamese": "as", "Bengali": "bn",
    "Burmese": "my", "Chinese (Simplified)": "zh-CN", "Chinese (Traditional)": "zh-TW", "Dutch": "nl",
    "English": "en", "French": "fr", "German": "de", "Gujarati": "gu", "Hindi": "hi", "Indonesian": "id",
    "Italian": "it", "Japanese": "ja", "Kannada": "kn", "Korean": "ko", "Malayalam": "ml", "Marathi": "mr",
    "Nepali": "ne", "Odia (Oriya)": "or", "Persian": "fa", "Portuguese": "pt", "Punjabi": "pa",
    "Russian": "ru", "Spanish": "es", "Swahili": "sw", "Tamil": "ta", "Telugu": "te", "Thai": "th",
    "Turkish": "tr", "Urdu": "ur", "Vietnamese": "vi", "Zulu": "zu"
}

# Session state
if "output_text" not in st.session_state:
    st.session_state.output_text = ""
if "input_text" not in st.session_state:
    st.session_state.input_text = ""

# Layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("📝 Enter Text")
    input_text = st.text_area("Text to translate:", height=150, key="input_text")
    target_lang = st.selectbox("🌐 Choose language:", languages)

    col1a, col1b, col1c = st.columns([1, 1, 1])

    with col1a:
        if st.button("🔄 Translate"):
            if not input_text.strip():
                st.warning("⚠️ Enter some text to translate.")
            else:
                prompt = ChatPromptTemplate.from_messages([
                    ("system", "You are a professional translator. Translate the following text to {language}."),
                    ("user", "{text}")
                ]).invoke({"language": target_lang, "text": input_text})

                # Initialize LLM
                llm = ChatGroq(model="llama3-8b-8192")
                full_output = ""

                with st.spinner("Translating..."):
                    for chunk in llm.stream(prompt):
                        full_output += chunk.content
                        st.session_state.output_text = full_output
                        time.sleep(0.01)
                    st.success("✅ Translation completed!")
                    st.balloons()



    with col1b:
        if st.button("🔊 Speak Input"):
            if input_text:
                tts = gTTS(text=input_text, lang='en')
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
                    tts.save(fp.name)
                    st.audio(fp.name, format="audio/mp3")

with col2:
    st.subheader("💬 Translated Output")
    st.markdown(
        f"<div class='translated-text'>{st.session_state.output_text}</div>",
        unsafe_allow_html=True
    )

    if st.session_state.output_text:
        if st.button("🔊 Speak Output"):
            lang_code = lang_code_map.get(target_lang, "en")
            tts = gTTS(text=st.session_state.output_text, lang=lang_code)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
                tts.save(fp.name)
                st.audio(fp.name, format="audio/mp3")

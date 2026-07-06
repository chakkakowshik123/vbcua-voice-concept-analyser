import streamlit as st

from src.speech_to_text import SpeechToText
from src.semantic_analysis import SemanticAnalyzer
from src.audio_features import AudioFeatures
from src.scoring import ScoringEngine
from src.pdf_report import PDFReport

from src.ui import (
    show_header,
    show_sidebar,
    show_transcript,
    show_semantic,
    show_audio,
    show_overall,
    show_download,
    show_footer
)

from src.utils import (
    validate_audio,
    delete_temp_file
)

# ==========================================================
# Streamlit Page Configuration
# ==========================================================

st.set_page_config(
    page_title="Voice-Based Concept Understanding Analyser",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# Sidebar
# ==========================================================

show_sidebar()

# ==========================================================
# Header
# ==========================================================

show_header()

# ==========================================================
# Welcome Section
# ==========================================================

st.info(
    """
🎯 **Welcome!**

Upload your voice explanation and let Artificial Intelligence evaluate your conceptual understanding.

The system analyzes:

- 🎙 Speech-to-Text
- 🧠 Semantic Understanding
- 🎵 Audio Quality
- 🏆 Overall Performance
- 📄 Professional PDF Report
"""
)

# ==========================================================
# Topic Selection
# ==========================================================

topic = st.selectbox(
    "📚 Select Topic",
    (
        "Artificial Intelligence",
        "Machine Learning",
        "Cloud Computing",
        "Data Science"
    )
)

# ==========================================================
# Audio Upload
# ==========================================================

audio = st.file_uploader(
    "🎤 Upload Your Voice Recording",
    type=["wav", "mp3", "m4a"]
)

# ==========================================================
# Audio Preview
# ==========================================================

if audio is not None:

    st.success("✅ Audio uploaded successfully.")

    st.audio(audio)

    analyze_button = st.button(
        "🚀 Analyze Explanation",
        use_container_width=True
    )

else:

    analyze_button = False
# ==========================================================
# AI ANALYSIS PIPELINE
# ==========================================================

if analyze_button:

    try:

        # ----------------------------------------------
        # Validate Uploaded File
        # ----------------------------------------------

        validate_audio(audio)

        # ----------------------------------------------
        # Progress Indicator
        # ----------------------------------------------

        progress_bar = st.progress(0)

        status = st.empty()

        # ----------------------------------------------
        # Step 1 : Speech To Text
        # ----------------------------------------------

        status.info("🎙 Step 1/5 : Transcribing audio using OpenAI Whisper...")

        progress_bar.progress(10)

        stt = SpeechToText()

        transcript, audio_path = stt.transcribe_audio(audio)

        progress_bar.progress(30)

        # ----------------------------------------------
        # Step 2 : Semantic Analysis
        # ----------------------------------------------

        status.info("🧠 Step 2/5 : Performing semantic similarity analysis...")

        semantic = SemanticAnalyzer()

        similarity_score, feedback = semantic.analyze(
            topic,
            transcript
        )

        progress_bar.progress(55)

        # ----------------------------------------------
        # Step 3 : Audio Feature Extraction
        # ----------------------------------------------

        status.info("🎵 Step 3/5 : Extracting audio features...")

        audio_features = AudioFeatures()

        features = audio_features.analyze(
            audio_path,
            transcript
        )

        progress_bar.progress(75)

        # ----------------------------------------------
        # Step 4 : Overall AI Evaluation
        # ----------------------------------------------

        status.info("🏆 Step 4/5 : Calculating overall AI score...")

        scoring = ScoringEngine()

        overall_score, grade, recommendation = scoring.calculate(

            similarity_score,

            features["wpm"],

            features["pause_ratio"],

            features["filler_count"],

            features["energy"]

        )

        progress_bar.progress(90)

        # ----------------------------------------------
        # Step 5 : Generate PDF Report
        # ----------------------------------------------

        status.info("📄 Step 5/5 : Generating professional PDF report...")

        pdf = PDFReport()

        pdf_path = pdf.generate(

            topic,

            transcript,

            similarity_score,

            feedback,

            features,

            overall_score,

            grade,

            recommendation

        )

        progress_bar.progress(100)

        status.success("✅ AI Analysis Completed Successfully!")
        # ==================================================
        # DISPLAY RESULTS
        # ==================================================

        show_transcript(transcript)

        st.markdown("---")

        show_semantic(
            similarity_score,
            feedback
        )

        st.markdown("---")

        show_audio(
            features
        )

        st.markdown("---")

        show_overall(

            overall_score,

            grade,

            recommendation

        )

        st.markdown("---")

        show_download(
            pdf_path
        )
    # ==========================================================
    # ERROR HANDLING
    # ==========================================================

    except Exception as e:

        st.error("❌ An error occurred during analysis.")

        st.exception(e)

    # ==========================================================
    # CLEANUP
    # ==========================================================

    finally:

        try:

            if "audio_path" in locals():

                delete_temp_file(audio_path)

        except Exception:

            pass


# ==========================================================
# FOOTER
# ==========================================================

show_footer()

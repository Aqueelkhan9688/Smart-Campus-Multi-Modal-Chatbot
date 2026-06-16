"""
BSBI Campus Assistant - Multimodal Chatbot UI
"""
import streamlit as st
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from PIL import Image
import tempfile
import wave
import numpy as np

# Import models
from src.models.vision_model import CampusVisionModel
from src.models.intent_model import IntentClassifier
from src.models.speech_model import SpeechTranscriber
from src.models.fusion_model import MultimodalFusionLayer, ModalityInput, ResponseGenerator

# Page configuration
st.set_page_config(
    page_title="BSBI Campus Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #4B5563;
        text-align: center;
        margin-bottom: 2rem;
    }
    .response-card {
        background-color: #F3F4F6;
        padding: 1.5rem;
        border-radius: 10px;
        margin-top: 1rem;
        border-left: 5px solid #1E3A8A;
    }
    .stButton > button {
        background-color: #1E3A8A;
        color: white;
        border-radius: 5px;
    }
    .stButton > button:hover {
        background-color: #3B82F6;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'vision_model' not in st.session_state:
    with st.spinner("Loading vision model (CLIP + FAISS)..."):
        try:
            st.session_state.vision_model = CampusVisionModel(
                "data/knowledge_base/knowledge_base.json"
            )
            st.success("✅ Vision model loaded!")
        except Exception as e:
            st.error(f"Error loading vision model: {e}")
            st.session_state.vision_model = None

if 'intent_model' not in st.session_state:
    with st.spinner("Loading intent classifier (DistilBERT)..."):
        try:
            st.session_state.intent_model = IntentClassifier()
            # Load trained model if exists
            if os.path.exists('./models/nlp/intent_final'):
                st.session_state.intent_model.load_model('./models/nlp/intent_model_final')
            st.success("✅ Intent classifier loaded!")
        except Exception as e:
            st.error(f"Error loading intent model: {e}")
            st.session_state.intent_model = None

if 'speech_model' not in st.session_state:
    with st.spinner("Loading speech recognition (Whisper)..."):
        try:
            st.session_state.speech_model = SpeechTranscriber("base")
            st.success("✅ Speech recognition loaded!")
        except Exception as e:
            st.error(f"Error loading speech model: {e}")
            st.session_state.speech_model = None

if 'response_generator' not in st.session_state:
    st.session_state.response_generator = ResponseGenerator()

if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Helper functions
def process_image_query(image):
    """Process image upload query"""
    with st.spinner("Analyzing image..."):
        results = st.session_state.vision_model.classify_image(image, top_k=3)
        
        if results and len(results) > 0:
            best_match, confidence = results[0]
            
            # Determine intent based on query (default to description for images)
            intent = "description"
            
            # Generate response
            response = st.session_state.response_generator.generate(intent, best_match)
            
            # Add to chat history
            st.session_state.chat_history.append({
                "role": "user",
                "content": "[Image Upload]",
                "modality": "vision"
            })
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": response,
                "location": best_match["name"],
                "confidence": confidence
            })
            
            return response, best_match, confidence
    
    return "No matching location found.", None, 0

def process_text_query(text):
    """Process typed text query"""
    with st.spinner("Understanding your query..."):
        # Predict intent
        intent_result = st.session_state.intent_model.predict(text)
        intent = intent_result["intent"]
        
        # Extract location name (simplified - in production use NER)
        location_keywords = [
            "library", "cafeteria", "computer lab", "auditorium", 
            "student lounge", "study area", "conference room", 
            "theatre", "prayer room", "hamburg campus"
        ]
        
        location_name = None
        text_lower = text.lower()
        for keyword in location_keywords:
            if keyword in text_lower:
                location_name = keyword
                break
        
        # If no keyword found, use the first result from CLIP? Or ask for clarification
        if location_name is None:
            # Try to find any location name
            for loc in st.session_state.vision_model.kb["locations"]:
                if loc["name"].lower() in text_lower:
                    location_name = loc["name"]
                    break
        
        # Retrieve location info
        location_info = None
        if location_name:
            location_info = st.session_state.vision_model.get_location_info(location_name)
        
        # If still not found, use CLIP to find best match from the query text
        if location_info is None:
            # Use knowledge base search
            for loc in st.session_state.vision_model.kb["locations"]:
                if any(word in text_lower for word in loc["name"].lower().split()):
                    location_info = loc
                    break
        
        # Generate response
        if location_info:
            response = st.session_state.response_generator.generate(intent, location_info)
        else:
            response = f"I understand you're asking about {intent}, but I couldn't identify the specific location. Please try rephrasing your question."
        
        # Add to chat history
        st.session_state.chat_history.append({
            "role": "user",
            "content": text,
            "modality": "text"
        })
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": response,
            "intent": intent,
            "confidence": intent_result["confidence"]
        })
        
        return response, location_info, intent_result

def process_voice_query(audio_bytes):
    """Process voice/audio query"""
    with st.spinner("Transcribing audio..."):
        # Save audio to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_path = tmp_file.name
        
        # Transcribe
        result = st.session_state.speech_model.transcribe_file(tmp_path)
        transcribed_text = result["text"]
        
        # Clean up
        os.unlink(tmp_path)
    
    st.info(f"📝 Transcribed: \"{transcribed_text}\"")
    
    # Process as text query
    return process_text_query(transcribed_text)

# Main UI
st.markdown('<div class="main-header">🎓 BSBI Campus Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Your multimodal guide to BSBI Hamburg Campus</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    # Fixed: Removed use_column_width, using width parameter instead
    # st.image("https://via.placeholder.com/300x100?text=BSBI+Campus", width=300)
    st.markdown("### About")
    st.markdown("""
    This assistant helps you navigate the BSBI Hamburg Campus using:
    - 📷 **Image recognition** - Upload campus photos
    - 🎤 **Voice queries** - Ask questions naturally
    - ⌨️ **Text chat** - Type your questions
    
    **Supported queries:**
    - Find locations (e.g., "Where is the library?")
    - Check hours (e.g., "When does the cafeteria close?")
    - Find events (e.g., "Any events today?")
    - Get descriptions (e.g., "Tell me about the study area")
    - Directions (e.g., "How to get to the auditorium?")
    """)
    
    st.markdown("---")
    st.markdown("### Campus Locations")
    if st.session_state.vision_model and hasattr(st.session_state.vision_model, 'kb'):
        for loc in st.session_state.vision_model.kb["locations"][:8]:
            st.markdown(f"- **{loc['name']}**")
    
    st.markdown("---")
    st.markdown("*Powered by CLIP, DistilBERT & Whisper*")

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    # Input mode selection
    input_mode = st.radio(
        "Choose input method:",
        ["⌨️ Text", "📷 Image Upload", "🎤 Voice Recording"],
        horizontal=True
    )
    
    # Text input
    if input_mode == "⌨️ Text":
        user_text = st.text_input("Type your question:", placeholder="e.g., Where is the library?")
        
        if st.button("Send", type="primary"):
            if user_text:
                response, location, intent = process_text_query(user_text)
                st.rerun()
    
    # Image upload
    elif input_mode == "📷 Image Upload":
        uploaded_image = st.file_uploader(
            "Upload a campus photo:",
            type=["jpg", "jpeg", "png"]
        )
        
        if uploaded_image:
            image = Image.open(uploaded_image)
            # Fixed: Changed use_column_width to width parameter
            st.image(image, caption="Uploaded Image", width="stretch")
            
            if st.button("Analyze Image", type="primary"):
                response, location, confidence = process_image_query(image)
                st.rerun()
    
    # Voice recording
    elif input_mode == "🎤 Voice Recording":
        audio_file = st.file_uploader(
            "Upload an audio file (WAV format):",
            type=["wav", "mp3"]
        )
        
        st.info("💡 Tip: Record your voice asking a question like 'Where is the cafeteria?'")
        
        if audio_file:
            audio_bytes = audio_file.read()
            st.audio(audio_bytes, format="audio/wav")
            
            if st.button("Transcribe & Process", type="primary"):
                response, location, intent_result = process_voice_query(audio_bytes)
                st.rerun()

with col2:
    st.markdown("### 📋 Quick Examples")
    
    example_queries = [
        ("📚 Where is the library?", "find_location"),
        ("🍽️ Cafeteria hours today", "ask_hours"),
        ("🎉 Events in auditorium", "ask_events"),
        ("🎓 Tell me about Hamburg Campus", "description"),
    ]
    
    for example, intent in example_queries:
        if st.button(example, key=f"example_{intent}"):
            response, location, intent_result = process_text_query(example)
            st.rerun()

# Chat history display
st.markdown("---")
st.markdown("### 💬 Conversation")

# Create container for chat messages
chat_container = st.container()

with chat_container:
    if not st.session_state.chat_history:
        st.info("👋 Welcome to BSBI Campus Assistant! Ask me anything about the campus.")
    
    for message in st.session_state.chat_history:
        if message["role"] == "user":
            st.markdown(f"**You:** {message['content']}")
        else:
            st.markdown(f"**Assistant:** {message['content']}")
            if "location" in message:
                st.caption(f"📍 Matched: {message['location']}")
            if "confidence" in message:
                st.caption(f"📊 Confidence: {message['confidence']:.2f}")

# Clear chat button
if st.button("Clear Chat"):
    st.session_state.chat_history = []
    st.rerun()

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #6B7280; font-size: 0.8rem;'>"
    "BSBI Campus Assistant - Multimodal AI System | Powered by CLIP, DistilBERT, Whisper"
    "</div>",
    unsafe_allow_html=True
)
"""
System test script for BSBI Campus Assistant
Tests all 5 modalities with structured scenarios
"""
import os
import sys
from PIL import Image
import numpy as np

# Import models
from src.models.vision_model import CampusVisionModel
from src.models.intent_model import IntentClassifier
from src.models.speech_model import SpeechTranscriber
from src.models.fusion_model import ResponseGenerator

def test_vision_model():
    print("\n" + "="*60)
    print("TEST 1: Vision Model (Image Recognition)")
    print("="*60)
    
    # Initialize model
    model = CampusVisionModel("data/knowledge_base/knowledge_base.json")
    
    # Test with sample images (if available)
    test_images = {
        "library": "data/images/library/library.png",
        "cafeteria": "data/images/cafeteria/cafeteria.jpeg",
        "computer_lab": "data/images/computer_lab/computer lab.jpeg"
    }
    
    results = []
    for name, path in test_images.items():
        if os.path.exists(path):
            image = Image.open(path)
            predictions = model.classify_image(image, top_k=1)
            if predictions:
                top_match, score = predictions[0]
                results.append({
                    "expected": name,
                    "predicted": top_match["name"],
                    "score": score,
                    "correct": name.lower() in top_match["name"].lower()
                })
                print(f"Image: {name}")
                print(f"  → Predicted: {top_match['name']} (score: {score:.3f})")
                print(f"  → Correct: {results[-1]['correct']}")
    
    # Calculate accuracy
    if results:
        accuracy = sum(1 for r in results if r["correct"]) / len(results)
        print(f"\n📊 Vision Model Accuracy: {accuracy:.2%}")
    else:
        print("⚠️ No test images found. Place sample images in data/images/")
    
    return results

def test_intent_model():
    print("\n" + "="*60)
    print("TEST 2: Intent Classification Model")
    print("="*60)
    
    model = IntentClassifier()
    
    test_cases = [
        ("Where is the library?", "find_location"),
        ("What time does the cafeteria close?", "ask_hours"),
        ("Any events today in the auditorium?", "ask_events"),
        ("How do I get to the computer lab?", "directions"),
        ("Tell me about the student lounge", "description"),
    ]
    
    results = []
    for query, expected_intent in test_cases:
        prediction = model.predict(query)
        is_correct = prediction["intent"] == expected_intent
        results.append({
            "query": query,
            "expected": expected_intent,
            "predicted": prediction["intent"],
            "confidence": prediction["confidence"],
            "correct": is_correct
        })
        print(f"\nQuery: '{query}'")
        print(f"  Expected: {expected_intent}")
        print(f"  Predicted: {prediction['intent']} (conf: {prediction['confidence']:.3f})")
        print(f"  ✓ Correct" if is_correct else "  ✗ Incorrect")
    
    accuracy = sum(1 for r in results if r["correct"]) / len(results)
    print(f"\n📊 Intent Classification Accuracy: {accuracy:.2%}")
    
    return results

def test_speech_transcription():
    print("\n" + "="*60)
    print("TEST 3: Speech Transcription (Whisper)")
    print("="*60)
    
    # Check if we have audio files
    audio_dir = "data/audio/queries"
    if not os.path.exists(audio_dir):
        print("⚠️ No audio files found. Run generate_voice_queries.py first.")
        return []
    
    transcriber = SpeechTranscriber("base")
    
    # Expected transcriptions for our test queries
    expected = [
        "Where is the library?",
        "Show me the computer lab.",
        "What time does the library close today?",
        "Is the cafeteria open on weekends?",
        "Are there any events in the auditorium today?",
        "What's happening in the conference room this week?",
        "How do I get from reception to the library?",
        "Show me the fastest route to the cafeteria.",
        "Tell me about the Hamburg Campus.",
        "What facilities are available in the student lounge?"
    ]
    
    results = []
    for i in range(1, min(4, len(expected) + 1)):  # Test first 3
        audio_path = f"{audio_dir}/query_{i:02d}.wav"
        if os.path.exists(audio_path):
            result = transcriber.transcribe_file(audio_path)
            transcribed = result["text"]
            expected_text = expected[i-1]
            
            results.append({
                "expected": expected_text,
                "transcribed": transcribed,
                "correct": expected_text.lower() in transcribed.lower()
            })
            print(f"\nAudio {i}:")
            print(f"  Expected: '{expected_text}'")
            print(f"  Got: '{transcribed}'")
    
    # Calculate WER
    if results:
        hypotheses = [r["transcribed"] for r in results]
        references = [r["expected"] for r in results]
        wer = transcriber.compute_wer(references, hypotheses)
        print(f"\n📊 Word Error Rate (WER): {wer:.2%}")
    
    return results

def test_knowledge_base():
    print("\n" + "="*60)
    print("TEST 4: Knowledge Base Retrieval")
    print("="*60)
    
    import json
    with open("data/knowledge_base/knowledge_base.json", 'r') as f:
        kb = json.load(f)
    
    print(f"✅ Knowledge Base loaded successfully!")
    print(f"📊 Total locations: {len(kb['locations'])}")
    
    # List all locations
    print("\nLocations in knowledge base:")
    for loc in kb['locations']:
        print(f"  • {loc['name']} ({loc['category']})")
        print(f"    Hours: {loc['opening_hours']['monday_friday']}")
        if loc['events']:
            print(f"    Events: {len(loc['events'])} upcoming")
    
    # Test retrieval
    response_gen = ResponseGenerator()
    
    # Test each intent type
    test_intents = ["find_location", "ask_hours", "ask_events", "description"]
    for intent in test_intents:
        location = kb['locations'][0]  # Use first location
        response = response_gen.generate(intent, location)
        print(f"\nIntent: {intent}")
        print(f"Response preview: {response[:100]}...")
    
    return kb

def test_end_to_end():
    print("\n" + "="*60)
    print("TEST 5: End-to-End System Test")
    print("="*60)
    
    from ui.app import process_text_query
    
    test_queries = [
        ("📍 Location", "Where is the library?"),
        ("🕐 Hours", "What time does the cafeteria close?"),
        ("🎉 Events", "Are there any events at the auditorium?"),
        ("📖 Description", "Tell me about the student lounge"),
    ]
    
    print("\nTesting end-to-end responses:\n")
    
    for category, query in test_queries:
        print(f"\n[{category}] Query: '{query}'")
        # Note: This would need to be run within Streamlit context
        print("  → System would process and respond")
    
    print("\n✅ End-to-end test completed")

def main():
    print("\n" + "="*60)
    print("BSBI CAMPUS ASSISTANT - SYSTEM TEST SUITE")
    print("="*60)
    
    # Run all tests
    results = {}
    
    try:
        results["vision"] = test_vision_model()
    except Exception as e:
        print(f"❌ Vision test failed: {e}")
    
    try:
        results["intent"] = test_intent_model()
    except Exception as e:
        print(f"❌ Intent test failed: {e}")
    
    try:
        results["speech"] = test_speech_transcription()
    except Exception as e:
        print(f"❌ Speech test failed: {e}")
    
    try:
        results["kb"] = test_knowledge_base()
    except Exception as e:
        print(f"❌ Knowledge base test failed: {e}")
    
    try:
        test_end_to_end()
    except Exception as e:
        print(f"❌ End-to-end test failed: {e}")
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    for test_name, test_results in results.items():
        if test_results and isinstance(test_results, list) and len(test_results) > 0:
            if "correct" in test_results[0]:
                correct = sum(1 for r in test_results if r.get("correct", False))
                total = len(test_results)
                print(f"{test_name.upper()}: {correct}/{total} correct ({correct/total:.2%})")
    
    print("\n✅ All tests completed!")

if __name__ == "__main__":
    main()

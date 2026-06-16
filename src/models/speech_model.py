"""
Speech recognition using Whisper
"""
import whisper
import torch
import numpy as np
import soundfile as sf
import os
from typing import Optional, Dict

class SpeechTranscriber:
    def __init__(self, model_size: str = "base"):
        """
        Initialize Whisper model for speech recognition
        
        Available sizes: tiny, base, small, medium, large
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading Whisper {model_size} model on {self.device}...")
        self.model = whisper.load_model(model_size, device=self.device)
        print("Whisper model loaded successfully!")
        
    def transcribe_file(self, audio_path: str) -> Dict:
        """
        Transcribe audio file to text
        
        Args:
            audio_path: Path to audio file (wav, mp3, etc.)
        
        Returns:
            Dictionary with transcribed text and metadata
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        result = self.model.transcribe(
            audio_path,
            language="en",  # English
            task="transcribe",
            fp16=torch.cuda.is_available()
        )
        
        return {
            "text": result["text"],
            "language": result["language"],
            "segments": result.get("segments", [])
        }
    
    def transcribe_audio_data(self, audio_data: np.ndarray, sample_rate: int = 16000) -> Dict:
        """
        Transcribe raw audio data to text
        
        Args:
            audio_data: numpy array of audio samples
            sample_rate: sample rate of the audio data
        
        Returns:
            Dictionary with transcribed text
        """
        # Whisper expects 16kHz audio
        if sample_rate != 16000:
            # Simple resampling (should use librosa in production)
            import scipy.signal
            audio_data = scipy.signal.resample(
                audio_data, 
                int(len(audio_data) * 16000 / sample_rate)
            )
        
        # Normalize
        audio_data = audio_data / np.max(np.abs(audio_data))
        
        result = self.model.transcribe(
            audio_data,
            language="en",
            task="transcribe"
        )
        
        return {
            "text": result["text"],
            "language": result["language"]
        }
    
    def compute_wer(self, reference_texts: list, hypothesis_texts: list) -> float:
        """
        Compute Word Error Rate for evaluation
        
        Simplified WER calculation
        """
        def wer(ref, hyp):
            ref_words = ref.lower().split()
            hyp_words = hyp.lower().split()
            
            # Simple Levenshtein distance
            if not ref_words:
                return 0 if not hyp_words else 1
            
            # Create distance matrix
            d = np.zeros((len(ref_words) + 1, len(hyp_words) + 1))
            for i in range(len(ref_words) + 1):
                d[i][0] = i
            for j in range(len(hyp_words) + 1):
                d[0][j] = j
            
            for i in range(1, len(ref_words) + 1):
                for j in range(1, len(hyp_words) + 1):
                    if ref_words[i-1] == hyp_words[j-1]:
                        cost = 0
                    else:
                        cost = 1
                    d[i][j] = min(
                        d[i-1][j] + 1,      # deletion
                        d[i][j-1] + 1,      # insertion
                        d[i-1][j-1] + cost   # substitution
                    )
            
            return d[len(ref_words)][len(hyp_words)] / len(ref_words)
        
        total_wer = 0
        for ref, hyp in zip(reference_texts, hypothesis_texts):
            total_wer += wer(ref, hyp)
        
        return total_wer / len(reference_texts)

# For testing
if __name__ == "__main__":
    transcriber = SpeechTranscriber("base")
    
    # Test with sample audio if available
    test_audio = "data/audio/queries/query_01.wav"
    if os.path.exists(test_audio):
        result = transcriber.transcribe_file(test_audio)
        print(f"Transcribed: '{result['text']}'")
        print(f"Language: {result['language']}")
    else:
        print("No test audio found. Create audio files first.")

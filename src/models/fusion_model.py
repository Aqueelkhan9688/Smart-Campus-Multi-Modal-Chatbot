"""
Multimodal Fusion Layer - Combines vision, text, and speech embeddings
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional, Tuple
from dataclasses import dataclass

@dataclass
class ModalityInput:
    vision_embedding: Optional[torch.Tensor] = None
    text_embedding: Optional[torch.Tensor] = None
    speech_embedding: Optional[torch.Tensor] = None

class MultimodalFusionLayer(nn.Module):
    """
    Fuses multiple modality embeddings into a unified representation
    Handles missing modalities via masking
    """
    def __init__(self, embedding_dim: int = 512, hidden_dim: int = 256, output_dim: int = 128):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        
        # Separate projection layers for each modality
        self.vision_proj = nn.Linear(embedding_dim, hidden_dim)
        self.text_proj = nn.Linear(embedding_dim, hidden_dim)
        self.speech_proj = nn.Linear(embedding_dim, hidden_dim)
        
        # Learnable embeddings for missing modalities
        self.missing_vision = nn.Parameter(torch.randn(hidden_dim))
        self.missing_text = nn.Parameter(torch.randn(hidden_dim))
        self.missing_speech = nn.Parameter(torch.randn(hidden_dim))
        
        # Fusion layers
        self.fusion_layer = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
        # Attention mechanism for weighted fusion (optional)
        self.attention = nn.MultiheadAttention(output_dim, num_heads=4, batch_first=True)
        
    def forward(self, modalities: ModalityInput) -> Dict:
        """
        Fuse multiple modalities
        
        Returns:
            Dictionary with fused embedding and modality masks
        """
        # Project each modality
        vision_proj = self.missing_vision  # Default
        if modalities.vision_embedding is not None:
            vision_proj = self.vision_proj(modalities.vision_embedding)
            vision_mask = 1
        else:
            vision_mask = 0
        
        text_proj = self.missing_text
        if modalities.text_embedding is not None:
            text_proj = self.text_proj(modalities.text_embedding)
            text_mask = 1
        else:
            text_mask = 0
        
        speech_proj = self.missing_speech
        if modalities.speech_embedding is not None:
            speech_proj = self.speech_proj(modalities.speech_embedding)
            speech_mask = 1
        else:
            speech_mask = 0
        
        # Concatenate all projections
        concatenated = torch.cat([vision_proj, text_proj, speech_proj], dim=-1)
        
        # Apply fusion layer
        fused_embedding = self.fusion_layer(concatenated)
        
        # Apply attention (with sequence length = 1)
        fused_embedding = fused_embedding.unsqueeze(1)  # Add sequence dimension
        attended, attention_weights = self.attention(fused_embedding, fused_embedding, fused_embedding)
        attended = attended.squeeze(1)
        
        return {
            "embedding": attended,
            "modality_mask": torch.tensor([vision_mask, text_mask, speech_mask]),
            "attention_weights": attention_weights
        }

class KnowledgeBaseRetriever:
    """
    Retrieves relevant information from knowledge base using fused embeddings
    """
    def __init__(self, knowledge_base_path: str, embedding_model):
        self.kb = self._load_kb(knowledge_base_path)
        self.embedding_model = embedding_model
        self.location_embeddings = self._precompute_embeddings()
    
    def _load_kb(self, path: str):
        import json
        with open(path, 'r') as f:
            return json.load(f)
    
    def _precompute_embeddings(self):
        """Precompute embeddings for all locations"""
        embeddings = []
        for loc in self.kb["locations"]:
            # Create descriptive text for each location
            text = f"{loc['name']} - {loc['description']} - Category: {loc['category']}"
            embedding = self._get_text_embedding(text)
            embeddings.append({
                "id": loc["id"],
                "embedding": embedding,
                "info": loc
            })
        return embeddings
    
    def _get_text_embedding(self, text: str) -> np.ndarray:
        """Get embedding for text (uses CLIP or similar)"""
        # Simplified - in production use actual model
        return np.random.randn(512)  # Placeholder
    
    def retrieve(self, query_embedding: torch.Tensor, top_k: int = 3) -> list:
        """Retrieve top-k most relevant locations"""
        query_np = query_embedding.detach().cpu().numpy()
        
        # Compute similarities
        similarities = []
        for loc in self.location_embeddings:
            sim = np.dot(query_np, loc["embedding"]) / (
                np.linalg.norm(query_np) * np.linalg.norm(loc["embedding"])
            )
            similarities.append((loc["info"], sim))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:top_k]

class ResponseGenerator:
    """
    Generate natural language responses based on intent and retrieved information
    """
    def __init__(self):
        self.response_templates = {
            "find_location": "📍 {name} is located at {location_ref}. {description}",
            "ask_hours": "🕐 {name} opening hours:\n• Monday-Friday: {mon_fri}\n• Saturday: {sat}\n• Sunday: {sun}",
            "ask_events": "🎉 Upcoming events at {name}:\n{events_list}",
            "directions": "🚶 To get to {name}:\n{description}\nLocation: {location_ref}",
            "description": "📖 About {name}:\n{description}\n📍 Location: {location_ref}\n🕐 Hours: {mon_fri}"
        }
    
    def generate(self, intent: str, location_info: Dict) -> str:
        """Generate response based on intent and location info"""
        
        if not location_info:
            return "I couldn't find information about that location. Please try another query."
        
        # Format events
        events_str = "No upcoming events scheduled."
        if location_info.get("events") and len(location_info["events"]) > 0:
            events_str = "\n".join([
                f"  • {e['name']} on {e['date']} at {e['time']}"
                for e in location_info["events"]
            ])
        
        # Get template
        template = self.response_templates.get(intent, self.response_templates["description"])
        
        # Fill template
        response = template.format(
            name=location_info["name"],
            description=location_info["description"],
            location_ref=location_info["location_ref"],
            mon_fri=location_info["opening_hours"]["monday_friday"],
            sat=location_info["opening_hours"]["saturday"],
            sun=location_info["opening_hours"]["sunday"],
            events_list=events_str
        )
        
        # Add helpful note for directions
        if intent == "directions":
            response += f"\n\n💡 Tip: {location_info['name']} is in {location_info['location_ref']}"
        
        return response

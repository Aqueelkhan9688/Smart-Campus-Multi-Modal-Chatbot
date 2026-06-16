"""
Vision model using CLIP + FAISS for zero-shot image classification
COMPLETELY FIXED - handles all return types correctly
"""
import torch
import numpy as np
import faiss
import json
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from typing import List, Dict, Tuple


class CampusVisionModel:
    def __init__(
        self,
        knowledge_base_path: str,
        model_name: str = "openai/clip-vit-base-patch32",
    ):
        """
        Initialize CLIP + FAISS vision retrieval system
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[INFO] Using device: {self.device}")

        # Load CLIP
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)

        # Load knowledge base
        with open(knowledge_base_path, "r") as f:
            self.kb = json.load(f)

        # Build text representations
        self.location_texts = self._build_location_texts()

        # Build FAISS index
        self.index, self.id_to_location = self._build_faiss_index()

    # ----------------------------
    # TEXT REPRESENTATION
    # ----------------------------
    def _build_location_texts(self) -> List[Dict]:
        """
        Create one strong CLIP prompt per location
        """
        items = []

        for loc in self.kb["locations"]:
            text = (
                f"A clear photo of {loc['name']} located on a university campus. "
                f"{loc['description']}. "
                f"This area is categorized as {loc['category']}."
            )

            items.append(
                {
                    "id": loc["id"],
                    "name": loc["name"],
                    "category": loc["category"],
                    "text": text,
                    "full_info": loc,
                }
            )

        return items

    # ----------------------------
    # ENCODERS
    # ----------------------------
    def _encode_text(self, text: str) -> np.ndarray:
        """
        Safe CLIP text encoder - bypasses get_text_features() and uses
        text_model + text_projection directly to guarantee correct joint-space embedding.
        """
        with torch.no_grad():
            inputs = self.processor(text=[text], return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            text_outputs = self.model.text_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
            )
            pooled_output = text_outputs.pooler_output
            emb = self.model.text_projection(pooled_output)

            # Normalize
            emb = emb / emb.norm(dim=-1, keepdim=True)

            # Return as numpy array
            return emb.cpu().numpy().astype('float32')[0]

    def _encode_image(self, image: Image.Image) -> np.ndarray:
        """
        Safe CLIP image encoder - bypasses get_image_features() and uses
        vision_model + visual_projection directly to guarantee correct joint-space embedding.
        """
        with torch.no_grad():
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            vision_outputs = self.model.vision_model(pixel_values=inputs["pixel_values"])
            pooled_output = vision_outputs.pooler_output
            emb = self.model.visual_projection(pooled_output)

            # Normalize
            emb = emb / emb.norm(dim=-1, keepdim=True)

            # Return as numpy array
            return emb.cpu().numpy().astype('float32')[0]

    # ----------------------------
    # FAISS INDEX BUILD
    # ----------------------------
    def _build_faiss_index(self):
        """
        Build FAISS index from CLIP text embeddings
        """
        embeddings = []
        id_to_location = {}

        print(f"[INFO] Building index for {len(self.location_texts)} locations...")

        for i, item in enumerate(self.location_texts):
            try:
                emb = self._encode_text(item["text"])
                embeddings.append(emb)
                id_to_location[i] = item["full_info"]
            except Exception as e:
                print(f"[WARN] Failed to encode {item['name']}: {e}")
                continue

        if not embeddings:
            print("[ERROR] No embeddings created")
            return None, {}

        embeddings = np.vstack(embeddings)
        dim = embeddings.shape[1]

        print(f"[INFO] Embedding dimension: {dim}")
        print(f"[INFO] Number of embeddings: {len(embeddings)}")

        # Create FAISS index
        index = faiss.IndexFlatIP(dim)

        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)
        index.add(embeddings)

        print(f"[INFO] FAISS index built successfully with {index.ntotal} entries")
        return index, id_to_location

    # ----------------------------
    # IMAGE CLASSIFICATION
    # ----------------------------
    def classify_image(
        self, image: Image.Image, top_k: int = 3
    ) -> List[Tuple[Dict, float]]:
        """
        Match image against campus locations using CLIP + FAISS
        """
        if self.index is None:
            print("[ERROR] FAISS index not built")
            return []

        try:
            image_features = self._encode_image(image)

            # Reshape to 2D if needed
            if image_features.ndim == 1:
                image_features = image_features.reshape(1, -1)

            # Verify dimensions match
            if image_features.shape[1] != self.index.d:
                print(f"[ERROR] Dimension mismatch: image {image_features.shape[1]} vs index {self.index.d}")
                return []

            # Normalize for cosine similarity (match index normalization)
            faiss.normalize_L2(image_features)

            k = min(top_k, self.index.ntotal)
            scores, indices = self.index.search(image_features, k)

            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx != -1 and idx in self.id_to_location:
                    results.append((self.id_to_location[idx], float(score)))

            return results

        except Exception as e:
            print(f"[ERROR] classify_image: {e}")
            import traceback
            traceback.print_exc()
            return []

    # ----------------------------
    # UTIL
    # ----------------------------
    def get_location_info(self, location_name: str) -> Dict:
        """
        Retrieve metadata by name
        """
        for loc in self.kb["locations"]:
            if loc["name"].lower() == location_name.lower():
                return loc
        return None

    def search_by_text(self, query: str, top_k: int = 3) -> List[Tuple[Dict, float]]:
        """
        Search locations by text query
        """
        if self.index is None:
            return []

        try:
            query_features = self._encode_text(query)
            query_features = query_features.reshape(1, -1)

            # Normalize for cosine similarity (match index normalization)
            faiss.normalize_L2(query_features)

            k = min(top_k, self.index.ntotal)
            scores, indices = self.index.search(query_features, k)

            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx != -1 and idx in self.id_to_location:
                    results.append((self.id_to_location[idx], float(score)))

            return results
        except Exception as e:
            print(f"[ERROR] search_by_text: {e}")
            return []


# ----------------------------
# TEST RUN
# ----------------------------
if __name__ == "__main__":
    model = CampusVisionModel("data/knowledge_base/knowledge_base.json")

    if model.index:
        print(f"\n✅ FAISS index: {model.index.ntotal} entries")
        print(f"✅ Index dimension: {model.index.d}")
        print(f"✅ Locations loaded: {len(model.location_texts)}")

        # Test text search
        results = model.search_by_text("library", top_k=3)
        print(f"\n📝 Test search 'library':")
        for loc, score in results:
            print(f"   {loc['name']}: {score:.3f}")
    else:
        print("❌ Failed to build FAISS index")
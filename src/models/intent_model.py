"""
Intent classification model using DistilBERT
Improved + stabilized for campus assistant use case
"""

import os
import torch
import numpy as np
from typing import List, Dict

from torch.utils.data import Dataset
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


# -----------------------
# INTENTS
# -----------------------
INTENTS = ["find_location", "ask_hours", "ask_events", "directions", "description"]
INTENT_TO_ID = {i: idx for idx, i in enumerate(INTENTS)}
ID_TO_INTENT = {idx: intent for intent, idx in INTENT_TO_ID.items()}


# -----------------------
# DATASET
# -----------------------
class IntentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            str(self.texts[idx]),
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


# -----------------------
# MODEL
# -----------------------
class IntentClassifier:
    def __init__(self, model_name="distilbert-base-uncased"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[INFO] Device: {self.device}")

        self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        self.model = DistilBertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=len(INTENTS),
            ignore_mismatched_sizes=True,
        ).to(self.device)

        self.training_data = self._create_training_data()

    # -----------------------
    # FIXED + EXPANDED DATA
    # -----------------------
    def _create_training_data(self) -> List[Dict]:
        data = []

        # ---------------- LOCATION (FIXED: stronger "where located")
        location_queries = [
            "Where is the library?",
            "Where is the library located?",
            "Library location",
            "Where exactly is the cafeteria?",
            "Where is the auditorium situated?",
            "Where can I find the student lounge?",
            "Where is the computer lab?",
            "I need the library location",
            "Find cafeteria",
            "Take me to the lecture hall",
            "Where is campus library?",
            "Where is administrative office?",
        ]

        # ---------------- HOURS
        hours_queries = [
            "What are the library hours?",
            "When does cafeteria open?",
            "Is library open now?",
            "Cafeteria closing time",
            "What time does auditorium close?",
            "Opening hours of computer lab",
            "Is student lounge open today?",
        ]

        # ---------------- EVENTS
        events_queries = [
            "Any events today?",
            "What's happening in auditorium?",
            "Campus events this week",
            "Workshops in computer lab",
            "Events near me",
            "Upcoming lectures",
        ]

        # ---------------- DIRECTIONS
        directions_queries = [
            "How do I get to the library?",
            "Directions to cafeteria",
            "Route to auditorium",
            "How to reach computer lab?",
            "Path from A to B",
        ]

        # ---------------- DESCRIPTION
        description_queries = [
            "Tell me about the library",
            "What is cafeteria like?",
            "Describe auditorium",
            "Campus information",
            "What facilities are in student lounge?",
            "Explain computer lab",
        ]

        for queries, intent in [
            (location_queries, "find_location"),
            (hours_queries, "ask_hours"),
            (events_queries, "ask_events"),
            (directions_queries, "directions"),
            (description_queries, "description"),
        ]:
            for q in queries:
                data.append(
                    {
                        "text": q,
                        "label": INTENT_TO_ID[intent],
                    }
                )

        return data

    # -----------------------
    # TRAINING
    # -----------------------
    def train(self, epochs=3, batch_size=8):
        texts = [x["text"] for x in self.training_data]
        labels = [x["label"] for x in self.training_data]

        X_train, X_val, y_train, y_val = train_test_split(
            texts, labels, test_size=0.2, random_state=42
        )

        train_ds = IntentDataset(X_train, y_train, self.tokenizer)
        val_ds = IntentDataset(X_val, y_val, self.tokenizer)

        def metrics(pred):
            labels = pred.label_ids
            preds = np.argmax(pred.predictions, axis=1)

            p, r, f1, _ = precision_recall_fscore_support(
                labels, preds, average="weighted"
            )
            acc = accuracy_score(labels, preds)

            return {
                "accuracy": acc,
                "f1": f1,
                "precision": p,
                "recall": r,
            }

        args = TrainingArguments(
            output_dir="./models/nlp/intent",
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            logging_steps=10,
            report_to="none",
        )

        trainer = Trainer(
            model=self.model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=metrics,
        )

        trainer.train()

        os.makedirs("./models/nlp/intent_final", exist_ok=True)
        self.model.save_pretrained("./models/nlp/intent_final")
        self.tokenizer.save_pretrained("./models/nlp/intent_final")

        print("[INFO] Model saved to ./models/nlp/intent_final")
        return trainer

    # -----------------------
    # PREDICT
    # -----------------------
    def predict(self, text: str) -> Dict:
        self.model.eval()

        enc = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            out = self.model(**enc)
            probs = torch.softmax(out.logits, dim=-1)

            pred = torch.argmax(probs, dim=-1).item()

        return {
            "intent": ID_TO_INTENT[pred],
            "confidence": probs[0][pred].item(),
        }

    # -----------------------
    # LOAD
    # -----------------------
    def load_model(self, path="./models/nlp/intent_final"):
        if os.path.exists(path):
            self.model = DistilBertForSequenceClassification.from_pretrained(
                path
            ).to(self.device)
            self.tokenizer = DistilBertTokenizer.from_pretrained(path)
            print(f"[INFO] Loaded model from {path}")
            return True
        return False


# -----------------------
# TEST
# -----------------------
if __name__ == "__main__":
    clf = IntentClassifier()

    print(f"Training samples: {len(clf.training_data)}")

    test = [
        "Where is the library located?",
        "Library opening hours?",
        "Any events today?",
        "How do I get to cafeteria?",
        "Tell me about auditorium",
    ]

    for t in test:
        r = clf.predict(t)
        print(t, "→", r)
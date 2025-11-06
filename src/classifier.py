"""
Document classifier using zero-shot transformer models (local only).
"""

from typing import Optional
import torch
from transformers import pipeline
from src import config


class DocumentClassifier:
    """Classifies documents using local zero-shot transformer models."""
    
    def __init__(self):
        """Initialize the zero-shot classification pipeline."""
        print(f"Loading classification model: {config.CLASSIFICATION_MODEL}")
        self.classifier = pipeline(
            "zero-shot-classification",
            model=config.CLASSIFICATION_MODEL,
            device=0 if torch.cuda.is_available() else -1  # Use GPU if available, else CPU
        )
        print("Classification model loaded successfully")
    
    def classify(self, text: str) -> tuple[str, float]:
        """
        Classify a document into one of the predefined categories.
        
        Args:
            text: Document text content
            
        Returns:
            Tuple of (classification_label, confidence_score)
        """
        if not text or len(text.strip()) == 0:
            return ("Unclassifiable", 0.0)
        
        # Truncate text if too long (most models have token limits)
        max_length = 512
        if len(text) > max_length:
            text = text[:max_length]
        
        try:
            result = self.classifier(
                text,
                candidate_labels=config.CLASSIFICATION_LABELS
            )
            
            # Get the highest confidence label
            label = result['labels'][0]
            score = result['scores'][0]
            
            # If confidence is below threshold, mark as Unclassifiable
            if score < config.CLASSIFICATION_THRESHOLD:
                return ("Unclassifiable", score)
            
            return (label, score)
        
        except Exception as e:
            print(f"Error during classification: {e}")
            return ("Unclassifiable", 0.0)
    
    def classify_batch(self, documents: dict[str, str]) -> dict[str, tuple[str, float]]:
        """
        Classify multiple documents.
        
        Args:
            documents: Dictionary mapping filename to text content
            
        Returns:
            Dictionary mapping filename to (label, confidence) tuple
        """
        results = {}
        
        for filename, text in documents.items():
            print(f"Classifying {filename}...")
            label, confidence = self.classify(text)
            results[filename] = (label, confidence)
            print(f"  -> {label} (confidence: {confidence:.3f})")
        
        return results


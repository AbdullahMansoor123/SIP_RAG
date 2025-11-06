"""
Core Document RAG System class for AI Document Classification and RAG System.
"""

import json
from pathlib import Path
from src import config
from src.document_processor import DocumentProcessor
from src.classifier import DocumentClassifier
from src.extractor import DataExtractor
from src.semantic_search import SemanticSearch
from src.qa_system import QASystem


class DocumentRAGSystem:
    """Main orchestrator for the document classification and RAG system."""
    
    def __init__(self):
        """Initialize all components."""
        self.processor = DocumentProcessor()
        self.classifier = None
        self.extractor = DataExtractor()
        self.semantic_search = SemanticSearch()
        self.qa_system = None
        
        # Data storage
        self.documents = {}
        self.classifications = {}
        self.extracted_data = {}
    
    def process_documents(self):
        """Process all documents: extract, classify, and extract data."""
        print("=" * 60)
        print("Processing Documents")
        print("=" * 60)
        
        # Step 1: Extract text from PDFs
        print("\n1. Extracting text from PDFs...")
        self.documents = self.processor.process_directory(config.DATA_DIR)
        print(f"   Processed {len(self.documents)} documents")
        
        if not self.documents:
            print("No documents found to process!")
            return
        
        # Step 2: Classify documents
        print("\n2. Classifying documents...")
        self.classifier = DocumentClassifier()
        classification_results = self.classifier.classify_batch(self.documents)
        
        # Step 3: Extract structured data
        print("\n3. Extracting structured data...")
        self.extracted_data = {}
        
        for filename, text in self.documents.items():
            label, confidence = classification_results[filename]
            self.classifications[filename] = label
            
            print(f"   Extracting data from {filename} ({label})...")
            extracted = self.extractor.extract(text, label, filename)
            
            # Combine classification and extracted data
            self.extracted_data[filename] = {
                "class": label,
                **extracted
            }
        
        # Step 4: Build semantic search index
        print("\n4. Building semantic search index...")
        self.semantic_search.build_index(self.documents)
        
        # Step 5: Initialize Q&A system
        print("\n5. Initializing Q&A system...")
        self.qa_system = QASystem(self.semantic_search)
        
        # Step 6: Save output
        print("\n6. Saving results...")
        self.save_output()
        
        print("\n" + "=" * 60)
        print("Processing Complete!")
        print("=" * 60)
    
    def save_output(self):
        """Save classification and extraction results to JSON."""
        output_data = {}
        
        for filename, data in self.extracted_data.items():
            output_data[filename] = data
        
        with open(config.OUTPUT_JSON, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"   Results saved to {config.OUTPUT_JSON}")
    
    def search(self, query: str):
        """Perform semantic search."""
        if not self.semantic_search.vectorstore:
            print("Index not built. Run 'process' command first.")
            return
        
        print(f"\nSearching for: '{query}'")
        print("-" * 60)
        
        results = self.semantic_search.search(query)
        
        if not results:
            print("No results found.")
            return
        
        for i, (filename, score, chunk) in enumerate(results, 1):
            print(f"\n{i}. {filename} (similarity: {score:.3f})")
            print(f"   {chunk[:200]}...")
    
    def answer_question(self, question: str):
        """Answer a question using RAG."""
        if not self.qa_system:
            print("Q&A system not initialized. Run 'process' command first.")
            return
        
        print(f"\nQuestion: {question}")
        print("-" * 60)
        
        answer = self.qa_system.answer(question)
        print(f"\nAnswer: {answer}")


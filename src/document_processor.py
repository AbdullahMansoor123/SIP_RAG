"""
Document processor using LangChain document loaders.
"""

from pathlib import Path
from typing import Dict, List
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from src import config


class DocumentProcessor:
    """Processes PDF documents using LangChain loaders and text splitters."""
    
    def __init__(self):
        """Initialize the document processor."""
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE * 4,  # Approximate character count
            chunk_overlap=config.CHUNK_OVERLAP * 4,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
    
    def extract_text(self, pdf_path: Path) -> str:
        """
        Extract text from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Extracted text content
        """
        try:
            loader = PyPDFLoader(str(pdf_path))
            documents = loader.load()
            # Combine all pages into single text
            text = "\n".join([doc.page_content for doc in documents])
            return self.clean_text(text)
        except Exception as e:
            print(f"Error extracting text from {pdf_path}: {e}")
            return ""
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize extracted text.
        
        Args:
            text: Raw extracted text
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        # Basic cleaning - LangChain handles most of this
        text = text.strip()
        return text
    
    def process_directory(self, directory: Path) -> Dict[str, str]:
        """
        Process all PDF files in a directory.
        
        Args:
            directory: Path to directory containing PDF files
            
        Returns:
            Dictionary mapping filename to extracted text
        """
        documents = {}
        
        if not directory.exists():
            print(f"Directory {directory} does not exist")
            return documents
        
        try:
            # Use LangChain DirectoryLoader
            loader = DirectoryLoader(
                str(directory),
                glob="*.pdf",
                loader_cls=PyPDFLoader,
                show_progress=True
            )
            
            loaded_docs = loader.load()
            
            # Extract text and metadata
            for doc in loaded_docs:
                # Get filename from metadata or source
                source = doc.metadata.get('source', '')
                filename = Path(source).name if source else 'unknown.pdf'
                
                print(f"Processing {filename}...")
                text = doc.page_content
                if text:
                    documents[filename] = self.clean_text(text)
                else:
                    print(f"Warning: Could not extract text from {filename}")
        
        except Exception as e:
            print(f"Error loading documents: {e}")
            # Fallback to manual processing
            pdf_files = list(directory.glob("*.pdf"))
            for pdf_file in pdf_files:
                print(f"Processing {pdf_file.name}...")
                text = self.extract_text(pdf_file)
                if text:
                    documents[pdf_file.name] = text
        
        return documents
    
    def load_and_split_documents(self, directory: Path) -> List[Document]:
        """
        Load and split documents into chunks using LangChain.
        
        Args:
            directory: Path to directory containing PDF files
            
        Returns:
            List of Document objects with metadata
        """
        if not directory.exists():
            print(f"Directory {directory} does not exist")
            return []
        
        try:
            # Load documents
            loader = DirectoryLoader(
                str(directory),
                glob="*.pdf",
                loader_cls=PyPDFLoader,
                show_progress=True
            )
            
            documents = loader.load()
            
            # Split documents into chunks
            chunks = self.text_splitter.split_documents(documents)
            
            print(f"Loaded {len(documents)} documents, split into {len(chunks)} chunks")
            return chunks
        
        except Exception as e:
            print(f"Error loading and splitting documents: {e}")
            return []

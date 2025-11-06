# AI Document Classification and RAG System

A local AI system for document classification, structured data extraction, semantic search, and question-answering using open-source tools only.

## Features

- **Document Classification**: Automatically classify PDF documents into categories (Invoice, Resume, Utility Bill, Other, Unclassifiable) using local transformer models
- **Structured Data Extraction**: Extract relevant fields from documents based on their type
- **Semantic Search**: Search documents by meaning using embeddings and FAISS
- **Question-Answering**: Ask questions about documents using RAG (Retrieval-Augmented Generation) with local LLM

## Requirements

- Python 3.8+
- Ollama installed and running (for LLM inference)
- Sufficient disk space for model downloads (~2-3 GB)

## Installation

1. **Clone or download this repository**

2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Install and setup Ollama**:
   - Download Ollama from https://ollama.ai
   - Install and start the Ollama service
   - Pull the required model:
     ```bash
     ollama pull llama3.2:1b
     ```

4. **Ensure Ollama is running**:
   - The default URL is `http://localhost:11434`
   - You can verify by visiting `http://localhost:11434/api/tags` in your browser

## Usage

### FastAPI Web API

Start the FastAPI server:

```bash
python api.py
# or
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

### Interactive API Documentation (Swagger UI)

Once the server is running, access the interactive API documentation at:

**Swagger UI**: http://localhost:8000/docs

The Swagger UI provides:
- Complete API documentation
- Interactive endpoint testing
- Request/response schemas
- Try it out functionality for all endpoints

### API Endpoints

All endpoints are accessible through Swagger UI at http://localhost:8000/docs. Here's a quick reference:

1. **Process Documents** - `POST /api/process`
   - Processes all PDFs in the data directory
   - Extracts text, classifies documents, extracts structured data
   - Builds semantic search index
   - Initializes Q&A system

2. **Semantic Search** - `POST /api/search`
   - Search documents by meaning
   - Request body: `{"query": "your search query", "top_k": 5}`

3. **Question-Answering** - `POST /api/qa`
   - Ask questions about documents using RAG
   - Request body: `{"question": "your question"}`

4. **Health Check** - `GET /api/health`
   - Check system status and initialization state

5. **List Documents** - `GET /api/documents`
   - Get list of all processed documents with classifications

6. **Get Document Details** - `GET /api/documents/{filename}`
   - Get detailed information about a specific document

## Libraries and Methods Used

### Document Processing
- **LangChain**: Document loading and text splitting
  - `DirectoryLoader` and `PyPDFLoader` for PDF extraction
  - `RecursiveCharacterTextSplitter` for intelligent chunking
- **pypdf**: PDF text extraction (used by LangChain loaders)

### Classification
- **transformers**: Zero-shot classification using `typeform/distilbert-base-uncased-mnli`
  - Runs entirely locally, no API calls
  - Uses zero-shot classification to avoid training

### Data Extraction
- **regex**: Pattern matching for dates, emails, phone numbers, amounts
- **phonenumbers**: Phone number parsing and formatting
- **python-dateutil**: Date parsing
- **Ollama (llama3.2:1b)**: LLM-assisted extraction for complex fields (invoice numbers, company names, etc.)

### Semantic Search
- **LangChain FAISS**: Vector store integration
- **sentence-transformers**: Text embeddings using `all-MiniLM-L6-v2` (via HuggingFaceEmbeddings)
- **FAISS**: Efficient similarity search using L2 distance

### Question-Answering
- **LangChain RetrievalQA**: Pre-built RAG chain for Q&A
- **Ollama (llama3.2:1b)**: Local LLM for generating answers
- **RAG Pipeline**: Retrieve relevant chunks → Generate answer with context

## Output Format

The `output/output.json` file contains classifications and extracted data:

```json
{
  "invoice_1.pdf": {
    "class": "Invoice",
    "invoice_number": "INV-1234",
    "date": "2025-01-01",
    "company": "ACME Ltd.",
    "total_amount": 350.5
  },
  "resume_1.pdf": {
    "class": "Resume",
    "name": "John Doe",
    "email": "john@example.com",
    "phone": "123-456-7890",
    "experience_years": 5
  }
}
```

## Configuration

Edit `config.py` to customize:
- Model names
- Classification threshold
- Chunk sizes for semantic search
- Ollama API URL
- File paths

## Technical Details

### Classification
- Uses zero-shot classification (no training required)
- Confidence threshold: 0.5 (documents below this are marked "Unclassifiable")
- All models run locally - no internet required after initial download

### Data Extraction
- Pattern-based extraction for common fields (dates, emails, phones, amounts)
- LLM-assisted extraction for complex fields (invoice numbers, company names, person names)
- Falls back to regex if LLM is unavailable

### Semantic Search (LangChain-powered)
- Documents are loaded using LangChain's `DirectoryLoader`
- Text is split using `RecursiveCharacterTextSplitter` with intelligent separators
- Embeddings generated using HuggingFaceEmbeddings (SentenceTransformers)
- FAISS vector store managed by LangChain for standardized interface
- Returns top-k most similar chunks with similarity scores
- Supports metadata filtering and source tracking

### Q&A System (LangChain-powered)
- Uses LangChain's `RetrievalQA` chain for structured RAG pipeline
- Retrieves top-3 most relevant chunks using semantic search
- Custom prompt template for consistent formatting
- Generates answer using local LLM (llama3.2:1b) via Ollama
- Includes source document citations in responses
- Falls back to manual implementation if chain initialization fails

## Troubleshooting

### Ollama Connection Error
- Ensure Ollama is running: `ollama serve`
- Check if the model is pulled: `ollama list`
- Verify the API URL in `config.py`

### Model Download Issues
- First run will download models (may take time)
- Ensure sufficient disk space (~2-3 GB)
- Check internet connection for initial download

### Classification Errors
- Ensure transformers library is installed
- Models download automatically on first use
- GPU is optional but recommended for faster inference

## Notes

- All processing runs locally - no internet required after initial setup
- No paid or hosted AI services are used
- Models are downloaded once and cached locally
- The system works offline after initial setup

## License

This project is for assessment purposes.


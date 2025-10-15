# Document-Based Question Answering API

A production-ready Python API for document indexing and question answering using vector embeddings and OpenAI GPT with streaming support, file uploads, and authentication.

## Features

- **File Upload Support**: PDF, TXT, and Markdown files
- **Streaming Responses**: Long LLM answers with Server-Sent Events
- **Authentication**: Bearer token authentication layer
- **Async Operations**: Fully asynchronous FastAPI routes
- **Simple Frontend**: Web UI for document upload and Q&A
- **Vector Search**: Semantic search using FAISS
- **Source Attribution**: Track which documents answered questions

## Tech Stack

- **Framework**: FastAPI (async)
- **Embeddings**: OpenAI text-embedding-ada-002
- **Vector Store**: FAISS
- **LLM**: OpenAI GPT-4
- **File Processing**: PyPDF2 for PDFs
- **Language**: Python 3.8+

## Setup Instructions

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd <your-repo-name>
```

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the root directory:

```bash
cp .env.example .env
```

Edit `.env` and add your credentials:

```
OPENAI_API_KEY=sk-your-actual-api-key-here
```

### 5. Run the server

```bash
uvicorn main:app --reload
```

The API will be available at `http://localhost:8000`

### 6. Access the Frontend

Open `index.html` in your browser or serve it with a simple HTTP server:

```bash
python -m http.server 8080
```

Then visit `http://localhost:8080` in your browser.

## API Documentation

Once running, visit:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

```bash
Authorization: Bearer your-secret-token-here
```

## API Endpoints

### 1. Upload File (PDF/TXT/MD)

**POST** `/upload`

Upload and index PDF, TXT, or Markdown files.

```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@document.pdf"
```

Response:
```json
{
  "status": "success",
  "doc_id": "abc123...",
  "filename": "document.pdf",
  "chunks_count": 15
}
```

### 2. Index Documents (JSON)

**POST** `/documents`

Index documents via JSON payload.

```bash
curl -X POST "http://localhost:8000/documents" \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [
      {
        "title": "My Document",
        "content": "Document content here..."
      }
    ]
  }'
```

### 3. Query Documents (Non-Streaming)

**POST** `/query`

Ask questions without streaming.

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is machine learning?",
    "top_k": 3,
    "stream": false
  }'
```

Response:
```json
{
  "answer": "Machine learning is...",
  "sources": [
    {
      "doc_id": "abc123",
      "title": "ML Introduction"
    }
  ],
  "relevant_chunks": 3
}
```

### 4. Query Documents (Streaming)

**POST** `/query`

Ask questions with streaming responses.

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Explain neural networks in detail",
    "top_k": 3,
    "stream": true
  }'
```


### 5. List Documents

**GET** `/documents`

List all indexed documents.

```bash
curl -X GET "http://localhost:8000/documents" 
```

### 6. Delete Document

**DELETE** `/documents/{doc_id}`

Delete a document by ID.

```bash
curl -X DELETE "http://localhost:8000/documents/{doc_id}" 
```

## Using the Frontend UI

1. Open `index.html` in your browser
2. Enter your API token (same as in `.env` file)
3. Upload documents using either:
   - **Upload File tab**: Choose PDF, TXT, or MD files
   - **JSON Upload tab**: Manually enter title and content
4. Ask questions in the query section
5. Toggle streaming for real-time responses
6. View and manage indexed documents in the list

## Testing the API

### Test File Upload

```bash
# Create a test file
echo "Machine learning is a method of data analysis that automates analytical model building." > test.txt

# Upload it
curl -X POST "http://localhost:8000/upload" \
  -F "file=@test.txt"
```

### Test JSON Upload

```bash
curl -X POST "http://localhost:8000/documents" \
  -H "Content-Type: application/json" \
  -d @sample_documents.json
```

### Test Query (Non-Streaming)

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is machine learning?",
    "stream": false
  }'
```

### Test Query (Streaming)

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Explain machine learning in detail",
    "stream": true
  }'
```

### Test List and Delete

```bash
# List all documents
curl -X GET "http://localhost:8000/documents" \

# Delete a document (replace {doc_id} with actual ID)
curl -X DELETE "http://localhost:8000/documents/{doc_id}"
```

## How It Works

1. **File Upload**: Files are uploaded via multipart form data, text is extracted (PDF parsing for PDFs)
2. **Document Chunking**: Documents are split into overlapping chunks for better context
3. **Embedding**: Each chunk is converted to a vector using OpenAI's embedding model
4. **Vector Storage**: Embeddings are stored in FAISS for efficient similarity search
5. **Query Processing**: Questions are embedded and matched against document chunks
6. **Answer Generation**: Top relevant chunks are sent to GPT-4 as context
7. **Streaming**: Long responses are streamed token-by-token using SSE

## Architecture Details

### Async Implementation
All routes and database operations are fully asynchronous using `asyncio.to_thread()` for blocking operations like OpenAI API calls.

## Libraries Used

- **FastAPI**: Async web framework with automatic API documentation
- **OpenAI**: For embeddings and GPT completions
- **FAISS**: Facebook's library for efficient vector similarity search
- **PyPDF2**: PDF text extraction
- **Pydantic**: Data validation and settings management
- **python-multipart**: File upload support
- **python-dotenv**: Environment variable management

## Project Structure

```
.
├── main.py                 # Main API application
├── index.html             # Frontend UI
├── requirements.txt       # Python dependencies
├── .env.example          # Environment variables template
├── sample_documents.json # Sample test data
└── README.md            # This file
```

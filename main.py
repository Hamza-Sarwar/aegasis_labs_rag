from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from openai import OpenAI
import faiss
import numpy as np
import os
from dotenv import load_dotenv
import uuid
import asyncio
import PyPDF2
import io

load_dotenv()

app = FastAPI(title="Document QA API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

EMBEDDING_MODEL = "text-embedding-ada-002"
LLM_MODEL = "gpt-4"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


class Document(BaseModel):
    title: str
    content: str


class DocumentList(BaseModel):
    documents: List[Document]


class Query(BaseModel):
    question: str
    top_k: Optional[int] = 3
    stream: Optional[bool] = False


class VectorStore:
    def __init__(self):
        self.dimension = 1536
        self.index = faiss.IndexFlatL2(self.dimension)
        self.doc_chunks = []
        self.metadata = []

    async def add_documents(self, doc_id: str, title: str, chunks: List[str], embeddings: np.ndarray):
        start_idx = len(self.doc_chunks)
        self.index.add(embeddings)
        for i, chunk in enumerate(chunks):
            self.doc_chunks.append(chunk)
            self.metadata.append({
                "doc_id": doc_id,
                "title": title,
                "chunk_index": i,
                "global_index": start_idx + i
            })

    async def search(self, query_embedding: np.ndarray, k: int):
        distances, indices = self.index.search(query_embedding, k)
        results = []
        for idx in indices[0]:
            if idx < len(self.doc_chunks):
                results.append({
                    "content": self.doc_chunks[idx],
                    "metadata": self.metadata[idx]
                })
        return results

    async def delete_document(self, doc_id: str):
        indices_to_remove = [i for i, meta in enumerate(self.metadata) if meta["doc_id"] == doc_id]
        if not indices_to_remove:
            return False

        keep_indices = [i for i in range(len(self.doc_chunks)) if i not in indices_to_remove]

        self.doc_chunks = [self.doc_chunks[i] for i in keep_indices]
        self.metadata = [self.metadata[i] for i in keep_indices]

        if keep_indices:
            embeddings = []
            for idx in keep_indices:
                chunk_embedding = await self.get_embedding(self.doc_chunks[keep_indices.index(idx)])
                embeddings.append(chunk_embedding)

            self.index = faiss.IndexFlatL2(self.dimension)
            if embeddings:
                self.index.add(np.array(embeddings).astype('float32'))
        else:
            self.index = faiss.IndexFlatL2(self.dimension)

        return True

    async def get_embedding(self, text: str):
        response = await asyncio.to_thread(
            client.embeddings.create,
            model=EMBEDDING_MODEL,
            input=text
        )
        return np.array(response.data[0].embedding).astype('float32')

    def list_documents(self):
        docs = {}
        for meta in self.metadata:
            doc_id = meta["doc_id"]
            if doc_id not in docs:
                docs[doc_id] = {
                    "doc_id": doc_id,
                    "title": meta["title"]
                }
        return list(docs.values())


vector_store = VectorStore()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


async def get_embeddings(texts: List[str]):
    response = await asyncio.to_thread(
        client.embeddings.create,
        model=EMBEDDING_MODEL,
        input=texts
    )
    embeddings = [item.embedding for item in response.data]
    return np.array(embeddings).astype('float32')


async def generate_answer_stream(question: str, context: str):
    prompt = f"""Based on the following context, answer the question. If the answer cannot be found in the context, say so.

Context:
{context}

Question: {question}

Answer:"""

    response = await asyncio.to_thread(
        client.chat.completions.create,
        model=LLM_MODEL,
        messages=[
            {"role": "system",
             "content": "You are a helpful assistant that answers questions based on provided context."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7,
        max_tokens=500,
        stream=True
    )

    for chunk in response:
        if chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


async def generate_answer(question: str, context: str):
    prompt = f"""Based on the following context, answer the question. If the answer cannot be found in the context, say so.

Context:
{context}

Question: {question}

Answer:"""

    response = await asyncio.to_thread(
        client.chat.completions.create,
        model=LLM_MODEL,
        messages=[
            {"role": "system",
             "content": "You are a helpful assistant that answers questions based on provided context."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7,
        max_tokens=500
    )

    return response.choices[0].message.content


async def extract_text_from_pdf(file_content: bytes) -> str:
    pdf_file = io.BytesIO(file_content)
    pdf_reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text() + "\n"
    return text


async def process_file(file: UploadFile) -> str:
    content = await file.read()

    if file.filename.endswith('.pdf'):
        return await extract_text_from_pdf(content)
    elif file.filename.endswith('.txt'):
        return content.decode('utf-8')
    elif file.filename.endswith('.md'):
        return content.decode('utf-8')
    else:
        raise HTTPException(status_code=400, detail="Unsupported file format. Use PDF, TXT, or MD files.")


@app.post("/documents")
async def index_documents(doc_list: DocumentList):
    indexed = []

    for doc in doc_list.documents:
        doc_id = str(uuid.uuid4())
        chunks = chunk_text(doc.content)

        if not chunks:
            continue

        embeddings = await get_embeddings(chunks)
        await vector_store.add_documents(doc_id, doc.title, chunks, embeddings)

        indexed.append({
            "doc_id": doc_id,
            "title": doc.title,
            "chunks_count": len(chunks)
        })

    return {
        "status": "success",
        "indexed_documents": indexed
    }


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        text_content = await process_file(file)

        doc_id = str(uuid.uuid4())
        chunks = chunk_text(text_content)

        if not chunks:
            raise HTTPException(status_code=400, detail="File contains no extractable text")

        embeddings = await get_embeddings(chunks)
        await vector_store.add_documents(doc_id, file.filename, chunks, embeddings)

        return {
            "status": "success",
            "doc_id": doc_id,
            "filename": file.filename,
            "chunks_count": len(chunks)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")


@app.post("/query")
async def query_documents(query: Query):
    if not vector_store.metadata:
        raise HTTPException(status_code=400, detail="No documents indexed yet")

    query_embedding = await vector_store.get_embedding(query.question)
    query_embedding = query_embedding.reshape(1, -1)

    results = await vector_store.search(query_embedding, query.top_k)

    if not results:
        raise HTTPException(status_code=404, detail="No relevant documents found")

    context = "\n\n".join([r["content"] for r in results])

    sources = []
    seen = set()
    for r in results:
        doc_id = r["metadata"]["doc_id"]
        if doc_id not in seen:
            sources.append({
                "doc_id": doc_id,
                "title": r["metadata"]["title"]
            })
            seen.add(doc_id)

    if query.stream:
        async def generate():
            yield f'data: {{"type": "sources", "data": {sources}}}\n\n'.encode()
            async for chunk in generate_answer_stream(query.question, context):
                yield f'data: {{"type": "content", "data": "{chunk}"}}\n\n'.encode()
            yield f'data: {{"type": "done"}}\n\n'.encode()

        return StreamingResponse(generate(), media_type="text/event-stream")
    else:
        answer = await generate_answer(query.question, context)
        return {
            "answer": answer,
            "sources": sources,
            "relevant_chunks": len(results)
        }


@app.get("/documents")
async def list_documents():
    docs = vector_store.list_documents()
    return {
        "total": len(docs),
        "documents": docs
    }


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    success = await vector_store.delete_document(doc_id)

    if not success:
        raise HTTPException(status_code=404, detail="Document not found")

    return {
        "status": "success",
        "message": f"Document {doc_id} deleted successfully"
    }


@app.get("/")
async def root():
    return {
        "message": "Document QA API",
        "endpoints": {
            "POST /documents": "Index new documents",
            "POST /upload": "Upload PDF/TXT/MD files",
            "POST /query": "Ask questions with optional streaming",
            "GET /documents": "List all documents",
            "DELETE /documents/{doc_id}": "Delete a document"
        }
    }
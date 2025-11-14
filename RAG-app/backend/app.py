from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader
import uvicorn

app = FastAPI()

# เปิด CORS (แก้ตามโดเมน frontend ที่ใช้จริงได้)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# โหลดโมเดลแปลงข้อความเป็น embedding (vector)
model = SentenceTransformer('all-MiniLM-L6-v2')

# เก็บข้อมูล chunks และ vector index
chunks: List[str] = []
index = None  # จะเก็บ FAISS index

import faiss

def split_text(text: str, max_len=500):
    # แบ่งข้อความเป็น chunks ยาวไม่เกิน max_len ตัวอักษร (คร่าวๆ)
    words = text.split()
    chunks = []
    current_chunk = []
    current_len = 0

    for w in words:
        current_len += len(w) + 1
        if current_len > max_len:
            chunks.append(" ".join(current_chunk))
            current_chunk = [w]
            current_len = len(w) + 1
        else:
            current_chunk.append(w)
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    content = await file.read()

    if file.filename.endswith(".pdf"):
        reader = PdfReader(file.file)
        full_text = ""
        for page in reader.pages:
            full_text += page.extract_text() + " "
    else:
        full_text = content.decode("utf-8")

    text_chunks = split_text(full_text)

    global chunks, index
    chunks = text_chunks

    # แปลงเป็น embeddings
    embeddings = model.encode(chunks)
    embeddings = np.array(embeddings).astype("float32")

    # สร้าง FAISS index แบบ L2 distance
    d = embeddings.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(embeddings)

    return {"message": f"Uploaded and processed {len(chunks)} chunks."}


@app.get("/chunks")
def get_chunks():
    return {"chunks": chunks}


from pydantic import BaseModel

class QueryRequest(BaseModel):
    question: str


@app.post("/query")
def query(request: QueryRequest):
    global index, chunks
    if not index or len(chunks) == 0:
        raise HTTPException(status_code=400, detail="No data uploaded yet")

    question_vector = model.encode([request.question]).astype("float32")

    # search top 3 closest chunks
    D, I = index.search(question_vector, k=3)
    results = [chunks[i] for i in I[0]]

    # รวมข้อความมาให้ (จะต่อ string หรือจะใช้ LLM ต่อก็ได้)
    answer = " ".join(results)

    return {"answer": answer}

if __name__ == "__main__":
    uvicorn.run("backend:app", host="127.0.0.1", port=8000, reload=True)

import os
import uuid
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from typing import List

# LangChain components
from langchain.text_splitter import CharacterTextSplitter
from langchain_cohere import CohereEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain

# Load environment variables from .env file
load_dotenv()

app = FastAPI()

# In-memory storage for conversation chains.
# A more robust solution would use Redis or a database.
conversations = {}

# --- PDF Processing Functions ---
def get_pdf_text(pdf_docs: List[bytes]) -> str:
    text = ''
    for pdf_content in pdf_docs:
        from io import BytesIO
        pdf_reader = PdfReader(BytesIO(pdf_content))
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text
    return text

def get_text_chunks(raw_text: str) -> List[str]:
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    return text_splitter.split_text(raw_text)

def get_vectorstore(text_chunks: List[str]):
    embeddings = CohereEmbeddings(
        model="embed-english-light-v3.0", 
        cohere_api_key=os.getenv("COHERE_API_KEY")
    )
    return FAISS.from_texts(texts=text_chunks, embedding=embeddings)

def get_conversation_chain(vectorstore):
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        memory=memory
    )

# --- API Endpoints ---
@app.post("/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    """
    Uploads PDF files, processes them, and creates a conversation chain.
    Returns a unique session_id for the user.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files were uploaded.")

    pdf_contents = [await file.read() for file in files]
    
    raw_text = get_pdf_text(pdf_contents)
    text_chunks = get_text_chunks(raw_text)
    vectorstore = get_vectorstore(text_chunks)
    
    session_id = str(uuid.uuid4())
    conversations[session_id] = get_conversation_chain(vectorstore)
    
    return {"session_id": session_id, "message": "Files processed successfully."}

class ChatRequest(BaseModel):
    session_id: str
    question: str

@app.post("/chat")
async def chat_with_documents(request: ChatRequest):
    """
    Handles a user's question for a given session.
    """
    conversation_chain = conversations.get(request.session_id)
    if not conversation_chain:
        raise HTTPException(status_code=404, detail="Invalid session ID. Please upload documents first.")
    
    response = conversation_chain({'question': request.question})
    answer = response['answer']
    
    return {"answer": answer}

@app.get("/")
def read_root():
    return {"message": "Chat with PDF API is running."}
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

ENV_FILE = Path(__file__).parent / ".env"
load_dotenv(ENV_FILE)

CHAT_MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "models/gemini-embedding-001"


def get_key():
    key = os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError(f"GOOGLE_API_KEY not found. Looked for a .env file at: {ENV_FILE} (exists: {ENV_FILE.exists()})")
    return key


def get_llm():
    return ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0.3, api_key=get_key())


def get_embeddings():
    return GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, api_key=get_key())
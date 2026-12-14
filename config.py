import torch
from langchain_huggingface import (
    ChatHuggingFace,
    HuggingFaceEmbeddings,
    HuggingFacePipeline,
)

CHAT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_chat_llm = None
_embeddings = None


def get_llm():
    global _chat_llm
    if _chat_llm is None:
        pipeline = HuggingFacePipeline.from_model_id(
            model_id=CHAT_MODEL,
            task="text-generation",
            device_map="auto",
            model_kwargs={"torch_dtype": "auto"},
            pipeline_kwargs={
                "max_new_tokens": 300,
                "do_sample": False,
                "return_full_text": False,
            },
        )
        _chat_llm = ChatHuggingFace(llm=pipeline)
    return _chat_llm


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,
            model_kwargs={"device": device},
            encode_kwargs={"batch_size": 64, "normalize_embeddings": True},
        )
    return _embeddings
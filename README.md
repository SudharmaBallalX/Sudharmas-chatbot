# Sudharma's Chatbot

A Streamlit chatbot with three modes: general chat, question answering over an uploaded PDF, and a tool-using assistant.

## Features

- **Chat** — Conversational answers with a short topic label and suggested follow-up.
- **PDF Q&A** — Upload a PDF, ask questions about its contents, optionally limit retrieval to a page, and inspect source excerpts.
- **Agent** — Ask for calculations, the current date and time, weather, or Wikipedia facts.

The chat model is `Qwen/Qwen2.5-1.5B-Instruct`; PDF embeddings use `sentence-transformers/all-MiniLM-L6-v2`. Hugging Face downloads these models the first time they are needed. The PDF index is kept in memory for the current Streamlit session.

## Requirements

- Python 3.10 or newer
- Internet access for downloading models and using weather and Wikipedia tools
- Sufficient memory and disk space for the Hugging Face models; a supported GPU can improve performance

## Setup

Create and activate a virtual environment, then install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt langchain-huggingface torch
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

PyTorch's best installation command can vary by operating system and GPU. If needed, use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) to choose the right command.

## Run

From the project directory, start the Streamlit app:

```bash
streamlit run app.py
```

Streamlit prints a local URL in the terminal; open it in a browser to use the chatbot. Choose a mode from the sidebar. In **PDF Q&A**, upload a PDF before asking a question.

## Configuration

The Streamlit theme is configured in `config.toml`. The model IDs and generation settings are in `config.py`. No API key is configured or required by the current application; model downloads and external weather/Wikipedia lookups require internet access.

## Project files

- `app.py` — Streamlit application entry point and mode selector
- `chat_mode.py` — General conversational chat
- `rag_mode.py` — PDF loading, indexing, retrieval, and question answering
- `agent_mode.py` — Tool-using assistant interface
- `tools.py` — Calculator, date/time, weather, and Wikipedia tools
- `config.py` — Hugging Face model and embedding initialization
- `config.toml` — Streamlit theme settings

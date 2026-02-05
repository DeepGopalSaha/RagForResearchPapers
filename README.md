# Research Paper RAG Assistant

A **research-focused Retrieval-Augmented Generation (RAG) application** that enables users to interactively query, understand, and analyze research papers using Large Language Models (LLMs).  
The system is designed specifically for **academic papers**, preserving their structure (sections, pages) and providing **traceable, section-aware citations**.

This tool is intended to help **beginner and early-stage researchers** navigate complex research literature efficiently.

---

## Features

- Load and process **multiple research papers (PDFs)** from a directory  
- **Section-aware document chunking** (e.g., Introduction, Methodology, Experiments)  
- Semantic retrieval using **FAISS vector search**  
- LLM-powered answers grounded strictly in retrieved context  
- **Citations with paper name, section, and page number**  
- Conversational interface with memory (Streamlit chatbot)  
- Clear distinction between:
  - Paper-supported facts
  - Proposed implementation or simulation ideas

---

## Conceptual Architecture

```
PDFs
 ↓
PDF Loader (PyPDFLoader)
 ↓
Section-aware Chunking
 ↓
Embeddings (Sentence Transformers)
 ↓
FAISS Vector Store
 ↓
Retriever (Top-K Semantic Search)
 ↓
Prompt Construction (Context + History)
 ↓
MetaLama (LLM)
 ↓
Answer + Section-Level Citations
```

---

## Tech Stack

- Python
- LangChain
- FAISS
- HuggingFace Transformers
- Sentence-Transformers (all-MiniLM-L6-v2)
- LLaMA-3 (via HuggingFace Endpoint)
- Streamlit
- PyPDFLoader

---

## Installation

```bash
git clone https://github.com/your-username/research-paper-rag.git
cd research-paper-rag
pip install -r requirements.txt
```

Create a `.env` file:

```env
HUGGINGFACEHUB_API_TOKEN=your_token_here
```

---

## Usage

### CLI

```bash
python main.py
```

### Streamlit App

```bash
streamlit run app.py
```

---

## Example Questions

- Explain the methodology used in this paper
- How is the model trained?
- What dataset assumptions does the paper make?
- Suggest a possible implementation based on the paper

---

## Design Principles

- No hallucinated implementation details  
- Answers grounded strictly in retrieved content  
- Explicit separation between paper content and proposed ideas  
- Transparent, explainable citations  

---

## Target Audience

- Beginner researchers  
- Undergraduate and graduate students  
- Research interns  



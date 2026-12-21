# AI RAG Based – PDF Knowledge Assistant

A Retrieval-Augmented Generation (RAG) application that allows users to ask questions about PDF documents and receive context-aware answers using Google Gemini.

## Overview

Traditional LLMs generate responses based on their pre-trained knowledge. However, they may not know the specific information contained in private documents.

This project addresses that limitation using Retrieval-Augmented Generation (RAG).

It extracts text from PDF documents, converts the text into embeddings, stores them in a vector database, and retrieves relevant information when a user asks a question. The retrieved context is then passed to Gemini to generate an answer.

## How It Works

1. **PDF Loading:** PyPDFLoader extracts text from PDF documents.
2. **Text Chunking:** LangChain's RecursiveCharacterTextSplitter divides the extracted text into smaller chunks.
3. **Embedding Generation:** HuggingFace converts text chunks into numerical vector representations.
4. **Vector Storage:** ChromaDB stores the embeddings along with their corresponding text.
5. **Similarity Search:** When a user asks a question, the system retrieves the most relevant chunks.
6. **Answer Generation:** Google Gemini uses the retrieved context to generate a response.
7. **User Interface:** Streamlit provides an interactive interface for asking questions and viewing answers.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| LangChain | RAG pipeline integration |
| PyPDFLoader | PDF text extraction |
| HuggingFace | Text embeddings |
| ChromaDB | Vector storage and retrieval |
| Google Gemini | Context-aware answer generation |
| Streamlit | User interface |

## Project Structure

```text
AI_RAG_BASED/
│
├── app.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
├── README.md
│
├── documents/
│   └── research.pdf
│
└── chroma_db/
```

Note: `.env`, `venv/`, `documents/`, and `chroma_db/` are excluded from Git where appropriate. The document and database folders may be created locally when running the application.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ypri2813-yashu/AI_RAG_BASED.git
cd AI_RAG_BASED
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the API key

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Get your API key from [Google AI Studio](https://aistudio.google.com/).

### 5. Add PDF documents

Place the PDF document in the `documents/` folder, following the file path expected by the application.

### 6. Run the application

```bash
streamlit run app.py
```

## Key Concepts Explored

- Retrieval-Augmented Generation (RAG)
- Text extraction and chunking
- Text embeddings and vector representations
- Semantic similarity search
- Vector databases
- Context-based LLM response generation
- Integration of LLMs with external knowledge sources

## Future Enhancements

- Support for multiple PDF documents.
- Conversation history.
- Improved retrieval accuracy.
- Document source references in generated answers.
- Support for additional document formats.

## Author

**Yashvanthika G**

Artificial Intelligence and Data Science Student

GitHub: [ypri2813-yashu](https://github.com/ypri2813-yashu)

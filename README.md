# 🤖 Self-Healing RAG

An AI-powered PDF Question Answering System using Retrieval-Augmented Generation (RAG), Large Language Models (LLMs), and semantic search.

The system retrieves relevant information from uploaded PDF documents, generates answers using an LLM, verifies the answers against the retrieved context, and retries retrieval when the initial answer cannot be verified.

## 🌐 Live Demo

Try the deployed application:

🚀 [Launch Self-Healing RAG](https://self-healing-rag-ctapppp45rynrtmmlwsqu72h.streamlit.app/)

## 🚀 Features

- PDF document upload
- PDF text extraction
- Intelligent text chunking
- Semantic search using Sentence Transformers
- Vector embeddings using `all-MiniLM-L6-v2`
- Context-based answer generation using Groq LLM
- Automatic retrieval retry (Self-Healing mechanism)
- Answer verification
- Hallucination prevention
- PDF source page references
- Interactive Streamlit web interface

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| Groq API | LLM-powered answer generation |
| GPT-OSS-20B | Language model |
| Sentence Transformers | Text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| Scikit-learn | Cosine similarity |
| PyPDF | PDF text extraction |
| NumPy | Numerical operations |

## 📁 Project Structure

```text
Self-Healing-RAG/
│
├── venv/
│
├── data/
│   ├── documents/
│   │   └── sample.pdf
│   │
│   └── processed/
│
├── src/
│   ├── __init__.py
│   ├── document_loader.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── retriever.py
│   ├── generator.py
│   └── evaluator.py
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

### 2. Open the project folder

```bash
cd Self-Healing-RAG
```

### 3. Create a virtual environment (first-time setup only)

```bash
python -m venv venv
```

### 4. Activate the virtual environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

After activation, `(venv)` should appear in the terminal.

### 5. Install dependencies

First-time setup only:

```bash
pip install -r requirements.txt
```

### 6. Configure the Groq API key

Create a `.env` file in the project root.

Add:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Get your API key from:

https://console.groq.com/keys

Never share your API key or upload your `.env` file to GitHub.

### 7. Run the application

```bash
streamlit run app.py
```

Open the application:

http://localhost:8501

## 🔄 How the System Works

1. User uploads a PDF document.
2. The PDF loader extracts text.
3. The text splitter divides the content into smaller chunks.
4. Sentence Transformers converts chunks into numerical embeddings.
5. The retriever finds relevant chunks using cosine similarity.
6. Groq LLM generates an answer using retrieved context.
7. The evaluator checks whether the answer is supported by the context.
8. If verification fails, the system retries retrieval with additional context.
9. If the answer still cannot be verified, the system rejects it.
10. The application displays the answer and source PDF page.

## 🧠 Self-Healing Mechanism

The project uses a two-attempt retrieval strategy.

**Attempt 1:** Retrieve the most relevant chunk and generate an answer.

**Attempt 2:** If the answer is not verified, retrieve more chunks and generate another answer.

**Final verification:** If the answer is still unsupported, return:

`Unable to verify the answer from the uploaded document.`

This helps reduce hallucinations and improves answer reliability.

## 🧪 Example Questions

Using the sample PDF:

| Question | Expected Answer |
|---|---|
| Who is the sales rep for the vendor? | Rahul Sharma |
| Who is the sales rep for the planner? | Amit Joshi |
| Who is the support rep for the vendor? | Priya Patil |
| Who is the support rep for the planner? | Not assigned |
| What is the CEO's mobile number? | Unable to verify |

## 🔐 Security Notes

- Keep API keys in `.env`.
- Never commit `.env` to GitHub.
- Use fictional or non-confidential documents for testing with external LLM APIs.
- Uploaded document context is sent to Groq for answer generation.

## ⚠️ Current Limitations

- The current answer evaluator is tailored to the sample partner-data structure.
- The application currently processes an uploaded PDF per session.
- Retrieval uses a configurable similarity threshold.
- The current self-healing strategy uses two retrieval attempts.

## 🚀 Future Enhancements

- Support multiple PDF documents.
- Add conversation history.
- Improve generic evidence verification.
- Add chat-style user interface.
- Display retrieved source chunks.
- Improve retrieval accuracy.
- Add document-level metadata filtering.
- Deploy the application online.

## 👩‍💻 Project Goal

To develop a practical GenAI-based system that improves the reliability of LLM responses by combining semantic retrieval, evidence-based generation, automatic verification, and self-healing retrieval.

**Project:** Self-Healing RAG  
**Domain:** Generative AI | LLM | RAG | NLP | Machine Learning

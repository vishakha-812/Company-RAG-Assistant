---

## ✨ Key Features

- 📄 **Multi-PDF Processing** — Ingest and query multiple company reports simultaneously
- 🧠 **RAG Pipeline** — Retrieval-Augmented Generation for hallucination-free answers
- ⚡ **Groq LLM** — Blazing fast inference using ChatGroq
- 🔍 **FAISS Vector Search** — Semantic similarity search across thousands of document chunks
- 🖥️ **Streamlit UI** — Clean, interactive web interface
- 🔒 **Secure Config** — API keys managed via `.env`

---

## 🏢 Supported Companies

| Company | Industry |
|---------|----------|
| 📊 Infosys | IT Services |
| 💻 Intel | Semiconductors |
| 🏦 JPMorgan | Banking |
| 🎬 Netflix | Streaming |
| 🖥️ Nvidia | AI / GPUs |
| ⚡ Reliance | Conglomerate |
| ☁️ Salesforce | SaaS |
| 🚗 Tesla | EV / Energy |
| 🏗️ Unitech | Real Estate |
| 💼 Wipro | IT Services |

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.11 |
| LLM | Groq |
| Framework | LangChain |
| Vector Store | FAISS |
| Embeddings | all-MiniLM-L6-v2 (HuggingFace) |
| UI | Streamlit |
| Package Manager | uv |

---

## ⚙️ Setup & Installation

```bash
# 1. Clone the repository
git clone https://github.com/vishakha-812/Company-RAG-Assistant.git
cd Company-RAG-Assistant

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirement.txt

# 4. Configure environment variables
cp .env.example .env
# Add your GROQ_API_KEY in .env

# 5. Run the app
streamlit run app.py
```

---


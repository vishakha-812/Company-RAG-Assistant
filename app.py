import streamlit as st
import os
from dotenv import load_dotenv
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from typing import List, Dict, Any, TypedDict
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END

load_dotenv()

# ============ CLASSES ============

class EmbeddingManager:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self._load_model()

    def _load_model(self):
        self.model = SentenceTransformer(self.model_name)

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        return self.model.encode(texts, show_progress_bar=False)


class VectorStore:
    def __init__(self, collection_name: str = "pdf_documents", persist_directory: str = "data/vector_store"):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None
        self._initialize_store()

    def _initialize_store(self):
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(name=self.collection_name)


class RAGRetriever:
    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(self, query: str, top_k: int = 5, score_threshold: float = 0.2) -> List[Dict]:
        embeddings = self.embedding_manager.generate_embeddings([query])
        query_embedding = embeddings[0]
        count = self.vector_store.collection.count()
        if count == 0:
            return []
        results = self.vector_store.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, count)
        )
        retrieved_docs = []
        if results['documents'] and results['documents'][0]:
            for i, (doc_id, document, metadata, distance) in enumerate(zip(
                results['ids'][0],
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0]
            )):
                similarity_score = 1 - (distance / 2)
                if similarity_score >= score_threshold:
                    retrieved_docs.append({
                        'id': doc_id,
                        'content': document,
                        'metadata': metadata,
                        'similarity_score': similarity_score,
                        'rank': len(retrieved_docs) + 1
                    })
        return retrieved_docs
    
    # ============ AGENT STATE ============

class AgentState(TypedDict):
    question: str
    documents: List[Dict]
    answer: str
    needs_retrieval: bool
    retrieval_attempts: int
    is_relevant: bool
    confidence: float
    sources: List[Dict]


# ============ NODES ============

def decide_retrieval(state: AgentState) -> AgentState:
    question = state["question"]
    retrieval_keywords = [
        "what", "how", "explain", "describe", "tell me",
        "revenue", "profit", "loss", "compare", "growth",
        "performance", "financial", "annual", "quarterly",
        "company", "stock", "earnings", "income"
    ]
    needs_retrieval = any(keyword in question.lower() for keyword in retrieval_keywords)
    return {**state, "needs_retrieval": needs_retrieval, "retrieval_attempts": 0}


def retrieve_documents(state: AgentState) -> AgentState:
    question = state["question"]
    attempts = state.get("retrieval_attempts", 0)
    is_comparison = any(word in question.lower() for word in ["compare", "vs", "versus", "difference"])
    top_k = 10 if is_comparison else 5
    documents = rag_retriever.retrieve(query=question, top_k=top_k, score_threshold=0.2)
    return {**state, "documents": documents, "retrieval_attempts": attempts + 1}


def generate_answer(state: AgentState) -> AgentState:
    question = state["question"]
    documents = state.get("documents", [])

    if documents:
        context = "\n\n".join([doc['content'] for doc in documents])
        sources = [{
            'source': doc['metadata'].get('source', 'unknown'),
            'page': doc['metadata'].get('page', 'unknown'),
            'score': doc['similarity_score']
        } for doc in documents]
        confidence = max([doc['similarity_score'] for doc in documents])
        prompt = f"""Based on the following context, answer the question concisely.
Context:
{context}

Question: {question}

Answer:"""
    else:
        prompt = f"Answer the following question: {question}"
        sources = []
        confidence = 0.0

    response = llm.invoke(prompt)
    return {**state, "answer": response.content, "sources": sources, "confidence": confidence}


def should_retrieve(state: AgentState) -> str:
    return "retrieve" if state["needs_retrieval"] else "generate"

# ============ OBJECTS ============

@st.cache_resource
def load_resources():
    embedding_manager = EmbeddingManager()
    vectorstore = VectorStore(
        collection_name="pdf_documents",
        persist_directory="data/vector_store"
    )
    rag_retriever = RAGRetriever(vectorstore, embedding_manager)
    llm = ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model_name="llama-3.3-70b-versatile",
        temperature=0.1
    )
    return rag_retriever, llm

rag_retriever, llm = load_resources()


# ============ LANGGRAPH ============

workflow = StateGraph(AgentState)
workflow.add_node("decide", decide_retrieval)
workflow.add_node("retrieve", retrieve_documents)
workflow.add_node("generate", generate_answer)
workflow.set_entry_point("decide")
workflow.add_conditional_edges("decide", should_retrieve, {
    "retrieve": "retrieve",
    "generate": "generate"
})
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)
app = workflow.compile()

# ============ STREAMLIT UI ============

st.set_page_config(
    page_title="Company RAG Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Company RAG Assistant")
st.markdown("Ask questions about **Tesla, Netflix, Nvidia, Reliance, Wipro** and more!")

# Sidebar
with st.sidebar:
    st.header("📁 Available Companies")
    companies = ["Tesla", "Netflix", "Nvidia", "Reliance", "Wipro", 
                 "Infosys", "Intel", "JPMorgan Chase", "Salesforce", "Unitech"]
    for company in companies:
        st.write(f"✅ {company}")
    
    st.divider()
    st.header("⚙️ Settings")
    top_k = st.slider("Number of sources", min_value=3, max_value=15, value=5)

# Main chat area
st.subheader("💬 Ask a Question")
query = st.text_input("Enter your question:", placeholder="What is Tesla's revenue in 2024?")

if st.button("Ask 🔍") and query:
    with st.spinner("Searching documents..."):
        result = app.invoke({
            "question": query,
            "documents": [],
            "answer": "",
            "needs_retrieval": False,
            "retrieval_attempts": 0,
            "is_relevant": False,
            "confidence": 0.0,
            "sources": []
        })
    
    # Answer
    st.subheader("📝 Answer")
    st.write(result['answer'])
    
    # Confidence
    confidence = result['confidence']
    st.metric("Confidence Score", f"{confidence:.2f}")
    
    # Sources
    if result['sources']:
        st.subheader("📚 Sources")
        for source in result['sources']:
            st.write(f"📄 **{source['source']}** | Page: {source['page']} | Score: {source['score']:.2f}")
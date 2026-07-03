# Agentic RAG

An advanced Retrieval-Augmented Generation (RAG) system built with **LangGraph** and **LangChain**, featuring a **FastAPI** backend and a **Streamlit** interactive UI.

This project implements an intelligent, agent-based RAG workflow that dynamically chunks documents, stores them in a **Qdrant** vector database, and queries them using OpenAI models. The agent is capable of context-aware retrieval, maintaining conversational memory, and routing between various reasoning steps before presenting an answer.

## 🚀 Features

- **Agentic Workflow:** Utilizes LangGraph to manage complex routing, tool calling, and state transitions for the RAG agent.
- **FastAPI Backend:** Provides robust and scalable REST API endpoints for uploading documents, querying the system, and managing the state.
- **Streamlit Frontend:** A user-friendly conversational interface to chat with the agent and upload documents.
- **Advanced Document Processing:** Uses `PyMuPDF4LLM` to extract markdown from PDFs and intelligent chunking strategies to prepare content for the vector database.
- **Vector Search:** Integrates with Qdrant for fast and scalable similarity search.
- **Execution Logging:** Detailed step-by-step logging of the agent's reasoning process and tool calls.

## 🛠️ Technology Stack

- **Core Frameworks:** [LangChain](https://python.langchain.com/), [LangGraph](https://langchain-ai.github.io/langgraph/)
- **Backend:** [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://www.uvicorn.org/)
- **Frontend:** [Streamlit](https://streamlit.io/)
- **Vector Store:** [Qdrant](https://qdrant.tech/)
- **LLM & Embeddings:** OpenAI (GPT-4 / GPT-3.5)
- **Document Parsing:** PyMuPDF, PyMuPDF4LLM

## ⚙️ Setup & Installation

1. **Clone the repository and navigate to the folder:**
   ```bash
   cd agentic_rag
   ```

2. **Install the dependencies:**
   Ensure you have Python installed, then run:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables:**
   Create a `.env` file in the `agentic_rag` directory (or wherever your `config.py` specifies) and add your API keys:
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   ```
   *(Add any other configuration variables required by `config.py`)*

## 🏃‍♂️ Running the Application

You will need to run the backend and frontend simultaneously in two separate terminal windows.

### 1. Start the FastAPI Backend

Navigate to the `app` directory and start the Uvicorn server:

```bash
cd app
uvicorn main:app --reload
```
*The backend API will be available at `http://127.0.0.1:8000`.*

### 2. Start the Streamlit Frontend

In a new terminal window, navigate to the `app` directory and run the Streamlit app:

```bash
cd app
streamlit run streamlit_app.py
```
*The Streamlit interface will open in your default browser, typically at `http://localhost:8501`.*

## 📁 Project Structure

```text
agentic_rag/
├── app/
│   ├── main.py              # FastAPI backend application
│   └── streamlit_app.py     # Streamlit frontend UI
├── core/
│   ├── rag_system.py        # Core RAG system integration
│   ├── document_manager.py  # Handles document storage and parsing
│   └── execution_logger.py  # Logging for agent reasoning steps
├── db/
│   ├── vector_db_manager.py # Qdrant vector database initialization
│   └── parent_store_manager.py # Manages source documents or metadata
├── rag_agent/
│   ├── graph.py             # LangGraph state graph definition
│   ├── nodes.py             # LangGraph nodes (functions for each step)
│   ├── edges.py             # Routing logic and conditional edges
│   ├── tools.py             # Tools accessible by the LangChain agent
│   └── schemas.py           # Pydantic schemas for structured outputs
├── config.py                # Global configuration variables
├── document_chunker.py      # Logic for splitting text into chunks
├── requirements.txt         # Project dependencies
└── utils.py                 # Helper functions (e.g., token counting)
```

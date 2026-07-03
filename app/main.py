import sys
import os
import uuid
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional, Dict, Any

from dotenv import load_dotenv
# Load environment variables from .env file
load_dotenv()

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Add agentic_rag to the Python path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

# Now we can import the agent files
import config
from core.rag_system import RAGSystem
from core.document_manager import DocumentManager
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

# Initialize the RAG system
rag_system = RAGSystem()
document_manager: DocumentManager | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global document_manager
    rag_system.initialize()
    document_manager = DocumentManager(rag_system)
    yield

app = FastAPI(
    title="Agentic RAG API",
    description="FastAPI application wrapping a LangGraph Agentic RAG system with document management and human-in-the-loop clarification.",
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS Middleware to make it accessible to frontend clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str
    thread_id: Optional[str] = None

class ChatResponse(BaseModel):
    thread_id: str
    status: str  # "success", "clarification_needed", or "error"
    response: str
    pending_clarifications: List[str]
    question_is_clear: bool
    messages: List[Dict[str, Any]]

def format_message(msg) -> Dict[str, Any]:
    """Helper to convert LangChain messages to a client-friendly JSON format."""
    role = "unknown"
    if isinstance(msg, HumanMessage):
        role = "user"
    elif isinstance(msg, AIMessage):
        role = "assistant"
    elif isinstance(msg, ToolMessage):
        role = "tool"
    else:
        role = msg.__class__.__name__.lower()
        
    return {
        "role": role,
        "content": msg.content,
        "name": getattr(msg, "name", None),
        "id": getattr(msg, "id", None),
        "tool_calls": getattr(msg, "tool_calls", None) if hasattr(msg, "tool_calls") else None
    }

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    thread_id = request.thread_id or str(uuid.uuid4())
    message_content = request.message.strip()
    
    if not message_content:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
        
    run_config = {"configurable": {"thread_id": thread_id}}
    
    try:
        if rag_system.agent_graph is None:
            raise HTTPException(status_code=503, detail="RAG System not fully initialized.")
            
        # Check current state of the graph
        state = rag_system.agent_graph.get_state(run_config)
        
        # If the graph is currently interrupted at "request_clarification"
        is_interrupted = len(state.next) > 0 and "request_clarification" in state.next
        
        if is_interrupted:
            # Resume graph: update state with the user's clarification response
            # We append a HumanMessage as a response to the clarification
            feedback_msg = HumanMessage(content=message_content)
            rag_system.agent_graph.update_state(
                run_config,
                {"messages": [feedback_msg]},
                as_node="request_clarification"
            )
            # Resume the run by invoking with None
            final_state = rag_system.agent_graph.invoke(None, run_config)
        else:
            # Normal invocation: start a new query or continue existing conversation
            user_msg = HumanMessage(content=message_content)
            final_state = rag_system.agent_graph.invoke(
                {"messages": [user_msg]},
                run_config
            )
            
        # Inspect final state
        # In LangGraph, invoke returns the full final state values
        messages = final_state.get("messages", [])
        question_is_clear = final_state.get("questionIsClear", False)
        pending_clarifications = final_state.get("pendingClarifications", [])
        
        # Determine status and response content
        # Check if the graph is interrupted now (i.e. it hit request_clarification again or for the first time)
        current_state = rag_system.agent_graph.get_state(run_config)
        now_interrupted = len(current_state.next) > 0 and "request_clarification" in current_state.next
        
        status = "clarification_needed" if now_interrupted else "success"
        
        # The last message is the response (either clarification request or final answer)
        last_msg = messages[-1] if messages else None
        response_text = last_msg.content if last_msg else "No response generated."
        
        return ChatResponse(
            thread_id=thread_id,
            status=status,
            response=response_text,
            pending_clarifications=pending_clarifications,
            question_is_clear=question_is_clear,
            messages=[format_message(m) for m in messages]
        )
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error executing agent: {str(e)}")

@app.get("/chat/{thread_id}/state", response_model=ChatResponse)
async def get_chat_state(thread_id: str):
    run_config = {"configurable": {"thread_id": thread_id}}
    try:
        if rag_system.agent_graph is None:
            raise HTTPException(status_code=503, detail="RAG System not fully initialized.")
            
        state = rag_system.agent_graph.get_state(run_config)
        if not state.values:
            return ChatResponse(
                thread_id=thread_id,
                status="success",
                response="",
                pending_clarifications=[],
                question_is_clear=True,
                messages=[]
            )
            
        messages = state.values.get("messages", [])
        question_is_clear = state.values.get("questionIsClear", False)
        pending_clarifications = state.values.get("pendingClarifications", [])
        
        is_interrupted = len(state.next) > 0 and "request_clarification" in state.next
        status = "clarification_needed" if is_interrupted else "success"
        
        last_msg = messages[-1] if messages else None
        response_text = last_msg.content if last_msg else ""
        
        return ChatResponse(
            thread_id=thread_id,
            status=status,
            response=response_text,
            pending_clarifications=pending_clarifications,
            question_is_clear=question_is_clear,
            messages=[format_message(m) for m in messages]
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching thread state: {str(e)}")

@app.delete("/chat/{thread_id}")
async def reset_chat_thread(thread_id: str):
    try:
        if rag_system.agent_graph is None:
            raise HTTPException(status_code=503, detail="RAG System not fully initialized.")
            
        rag_system.agent_graph.checkpointer.delete_thread(thread_id)
        return {"status": "success", "message": f"Thread {thread_id} reset successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error resetting thread {thread_id}: {str(e)}")

@app.post("/documents/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    if not document_manager:
        raise HTTPException(status_code=503, detail="RAG System not fully initialized.")
        
    temp_dir = tempfile.mkdtemp()
    uploaded_paths = []
    
    try:
        for file in files:
            if not file.filename:
                continue
            suffix = Path(file.filename).suffix.lower()
            if suffix not in [".pdf", ".md"]:
                continue
                
            temp_file_path = Path(temp_dir) / file.filename
            with open(temp_file_path, "wb") as f:
                shutil.copyfileobj(file.file, f)
            uploaded_paths.append(str(temp_file_path))
            
        if not uploaded_paths:
            raise HTTPException(status_code=400, detail="No valid PDF or Markdown files uploaded.")
            
        added, skipped = document_manager.add_documents(uploaded_paths)
        return {
            "status": "success",
            "message": f"Processed {len(files)} files.",
            "added": added,
            "skipped": skipped
        }
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error processing files: {str(e)}")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

@app.get("/documents")
async def list_documents():
    if not document_manager:
        raise HTTPException(status_code=503, detail="RAG System not fully initialized.")
    try:
        files = document_manager.get_markdown_files()
        return {"status": "success", "documents": files}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error listing documents: {str(e)}")

@app.delete("/documents")
async def clear_documents():
    if not document_manager:
        raise HTTPException(status_code=503, detail="RAG System not fully initialized.")
    try:
        document_manager.clear_all()
        return {"status": "success", "message": "All documents, vector indexes, and stores cleared."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error clearing documents: {str(e)}")

@app.post("/initialize")
async def force_initialize():
    try:
        global document_manager
        rag_system.initialize()
        document_manager = DocumentManager(rag_system)
        return {"status": "success", "message": "RAG system re-initialized."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error initializing RAG system: {str(e)}")

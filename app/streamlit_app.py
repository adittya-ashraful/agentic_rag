import uuid
import tempfile
from pathlib import Path
from typing import List, Dict, Any

import streamlit as st
import requests

API_BASE_URL = "http://localhost:8000"

st.set_page_config(page_title="Agentic RAG", page_icon="🤖", layout="wide")

# Initialize session state
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

st.title("🤖 Agentic RAG Chat")

# --- Sidebar UI ---
with st.sidebar:
    st.header("Document Management")
    
    # Upload Documents
    uploaded_files = st.file_uploader(
        "Upload PDF or Markdown files", 
        type=["pdf", "md"], 
        accept_multiple_files=True
    )
    
    if st.button("Process Uploaded Files") and uploaded_files:
        with st.spinner("Processing documents..."):
            try:
                files_payload = []
                for file in uploaded_files:
                    files_payload.append(
                        ("files", (file.name, file.getvalue(), "application/octet-stream"))
                    )
                response = requests.post(f"{API_BASE_URL}/documents/upload", files=files_payload)
                if response.status_code == 200:
                    data = response.json()
                    st.success(data.get("message", "Files processed successfully."))
                else:
                    st.error(f"Error: {response.text}")
            except Exception as e:
                st.error(f"Failed to connect to backend: {e}")
                
    st.divider()
    
    st.subheader("Indexed Documents")
    if st.button("Refresh Documents"):
        st.rerun()

    try:
        response = requests.get(f"{API_BASE_URL}/documents")
        if response.status_code == 200:
            docs = response.json().get("documents", [])
            if docs:
                for doc in docs:
                    st.text(Path(doc).name)
            else:
                st.info("No documents indexed.")
        else:
            st.error(f"Could not list documents: {response.text}")
    except Exception as e:
        st.error(f"Could not connect to backend: {e}")
        
    if st.button("Clear Documents", type="primary"):
        try:
            response = requests.delete(f"{API_BASE_URL}/documents")
            if response.status_code == 200:
                st.success("All documents cleared.")
                st.rerun()
            else:
                st.error(f"Error: {response.text}")
        except Exception as e:
            st.error(f"Could not connect to backend: {e}")
        
    st.divider()
    
    st.subheader("Session Controls")
    if st.button("Reset Chat"):
        try:
            requests.delete(f"{API_BASE_URL}/chat/{st.session_state.thread_id}")
        except Exception:
            pass
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

# --- Main Chat UI ---
# Fetch state from FastAPI
messages = []
is_interrupted = False
pending_clarifications = []
question_is_clear = False

try:
    state_response = requests.get(f"{API_BASE_URL}/chat/{st.session_state.thread_id}/state")
    if state_response.status_code == 200:
        state_data = state_response.json()
        messages = state_data.get("messages", [])
        pending_clarifications = state_data.get("pending_clarifications", [])
        is_interrupted = state_data.get("status") == "clarification_needed"
        question_is_clear = state_data.get("question_is_clear", False)
except Exception as e:
    # Only show warning if there are actually messages we are missing, or just ignore for new threads
    pass

# Display messages
for msg in messages:
    role = msg.get("role", "assistant")
    content = msg.get("content", "")
    
    # Skip tool messages in simple chat view, or display them conditionally
    if role == "tool":
        with st.expander(f"🛠️ Tool: {msg.get('name', 'Unknown')}"):
            st.write(content)
        continue
    
    with st.chat_message(role):
        st.write(content)
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            for tc in tool_calls:
                st.caption(f"Invoking tool `{tc.get('name')}`...")

if is_interrupted and pending_clarifications:
    st.warning("The agent requires clarification on the following points:")
    for point in pending_clarifications:
        st.markdown(f"- {point}")

# Handle User Input
user_input = st.chat_input("Ask a question...")

if user_input:
    # Immediately render the user's message
    with st.chat_message("user"):
        st.write(user_input)
        
    with st.spinner("Agent is thinking..."):
        try:
            chat_response = requests.post(
                f"{API_BASE_URL}/chat", 
                json={"message": user_input, "thread_id": st.session_state.thread_id}
            )
            if chat_response.status_code != 200:
                st.error(f"Error running agent: {chat_response.text}")
        except Exception as e:
            st.error(f"Error connecting to backend: {e}")
            
    st.rerun()

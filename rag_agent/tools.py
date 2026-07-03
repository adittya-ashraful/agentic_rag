from langchain_core.tools import tool
import config
from db.parent_store_manager import ParentStoreManager
from core.execution_logger import log_error, log_tool_end, log_tool_start

class ToolFactory:
    
    def __init__(self, collection, store=None):
        self.collection = collection
        self.parent_store_manager = ParentStoreManager()
        self.store = store
    
    def _search_child_chunks(self, query: str, limit: int = config.DEFAULT_RETRIEVAL_K) -> str:
        """Search document excerpts for evidence related to the user question.

        Use this as the first retrieval step. Results include parent IDs, file
        names, and short child-chunk excerpts. If excerpts are relevant but too
        fragmented to answer confidently, call retrieve_parent_chunks with the
        returned parent_id.
        
        Args:
            query: Focused search query with concrete keywords from the question.
            limit: Maximum number of child chunks to return.
        """
        log_tool_start("search_child_chunks", {"query": query, "limit": limit})
        try:
            results = self.collection.similarity_search(
                query,
                k=limit,
                score_threshold=config.RETRIEVAL_SCORE_THRESHOLD,
            )
            if not results:
                output = "NO_RELEVANT_CHUNKS"
                log_tool_end("search_child_chunks", output)
                return output

            output = config.CHILD_CHUNK_SEPARATOR.join([
                f"Parent ID: {doc.metadata.get('parent_id', '')}\n"
                f"File Name: {doc.metadata.get('source', '')}\n"
                f"Content: {doc.page_content.strip()}"
                for doc in results
            ])
            log_tool_end("search_child_chunks", output)
            return output

        except Exception as e:
            log_error("search_child_chunks", e)
            output = f"RETRIEVAL_ERROR: {str(e)}"
            log_tool_end("search_child_chunks", output)
            return output
    
    def _retrieve_parent_chunks(self, parent_id: str) -> str:
        """Retrieve the full parent chunk for a relevant child search result.

        Use this only after search_child_chunks returns a relevant parent_id and
        the child excerpt needs more surrounding context. Do not call this for
        parent IDs already available in compressed context.
    
        Args:
            parent_id: Parent chunk ID returned by search_child_chunks.
        """
        log_tool_start("retrieve_parent_chunks", {"parent_id": parent_id})
        try:
            parent = self.parent_store_manager.load_content(parent_id)
            if not parent:
                output = "NO_PARENT_DOCUMENT"
                log_tool_end("retrieve_parent_chunks", output)
                return output

            output = (
                f"Parent ID: {parent.get('parent_id', 'n/a')}\n"
                f"File Name: {parent.get('metadata', {}).get('source', 'unknown')}\n"
                f"Content: {parent.get('content', '').strip()}"
            )
            log_tool_end("retrieve_parent_chunks", output)
            return output

        except Exception as e:
            log_error("retrieve_parent_chunks", e)
            output = f"PARENT_RETRIEVAL_ERROR: {str(e)}"
            log_tool_end("retrieve_parent_chunks", output)
            return output
    
    def _save_memory(self, key: str, value: str) -> str:
        """Save a piece of information, preference, or fact to long-term memory.
        
        Args:
            key: A unique, short identifier for the memory (e.g., 'user_name', 'preferred_language').
            value: The information to save.
        """
        log_tool_start("save_memory", {"key": key, "value": value})
        try:
            if not self.store:
                return "MEMORY_ERROR: Store is not configured."
            self.store.put(("global_memory",), key, {"value": value})
            output = f"Successfully saved {key} to long-term memory."
            log_tool_end("save_memory", output)
            return output
        except Exception as e:
            log_error("save_memory", e)
            output = f"MEMORY_ERROR: {str(e)}"
            log_tool_end("save_memory", output)
            return output

    def _get_memory(self, key: str) -> str:
        """Retrieve a piece of information from long-term memory.
        
        Args:
            key: The unique identifier for the memory to retrieve.
        """
        log_tool_start("get_memory", {"key": key})
        try:
            if not self.store:
                return "MEMORY_ERROR: Store is not configured."
            result = self.store.get(("global_memory",), key)
            output = str(result.value.get("value", "")) if result and result.value else "Not found in memory."
            log_tool_end("get_memory", output)
            return output
        except Exception as e:
            log_error("get_memory", e)
            output = f"MEMORY_ERROR: {str(e)}"
            log_tool_end("get_memory", output)
            return output
            
    def create_tools(self) -> list:
        """Create and return the list of tools."""
        search_tool = tool("search_child_chunks")(self._search_child_chunks)
        retrieve_tool = tool("retrieve_parent_chunks")(self._retrieve_parent_chunks)
        save_memory_tool = tool("save_memory")(self._save_memory)
        get_memory_tool = tool("get_memory")(self._get_memory)
        
        return [search_tool, retrieve_tool, save_memory_tool, get_memory_tool]
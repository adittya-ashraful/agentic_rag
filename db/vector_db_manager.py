import os
from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore
from langchain_openai import OpenAIEmbeddings
import config

class VectorDbManager:
    def __init__(self):
        # Using text-embedding-3-small as the default dense embedding model (1536 dimensions)
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.client = QdrantClient(path=config.QDRANT_DB_PATH)

    def create_collection(self, collection_name: str) -> None:
        """Create the collection if it doesn't exist."""
        try:
            if not self.client.collection_exists(collection_name):
                from qdrant_client.models import VectorParams, Distance
                self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(size=1536, distance=Distance.COSINE)
                )
        except AttributeError:
            # Fallback for older versions of qdrant-client
            collections = self.client.get_collections().collections
            collection_names = [col.name for col in collections]
            if collection_name not in collection_names:
                from qdrant_client.models import VectorParams, Distance
                self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(size=1536, distance=Distance.COSINE)
                )

    def get_collection(self, collection_name: str) -> QdrantVectorStore:
        """Return a LangChain QdrantVectorStore wrapper over the client."""
        return QdrantVectorStore(
            client=self.client,
            collection_name=collection_name,
            embedding=self.embeddings,
        )

    def delete_collection(self, collection_name: str) -> None:
        """Delete the collection if it exists."""
        try:
            if self.client.collection_exists(collection_name):
                self.client.delete_collection(collection_name)
        except AttributeError:
            collections = self.client.get_collections().collections
            collection_names = [col.name for col in collections]
            if collection_name in collection_names:
                self.client.delete_collection(collection_name)
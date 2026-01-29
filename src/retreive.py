from typing import List

from langchain_community.vectorstores import Chroma
from langchain.schema import Document
from langchain.schema import BaseRetriever
from config import RetrievalConfig

def create_vector_store(chunks:List[Document], embedding_model, persist_directory:str | None=None)->Chroma:
   
    return Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory
        )
    
def create_retriever(vector_store:Chroma, k:int = RetrievalConfig.TOP_K)->BaseRetriever:

    return vector_store.as_retriever(
        search_type = RetrievalConfig.STRATEGY,
        search_kwargs = {"k":k},
    )

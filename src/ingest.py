from typing import List

# langchain - document loading & splitting
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

# embeddings
from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings
from config import EmbeddingConfig

# Load data
def _load_documents(pdf_path:str) -> List[Document]:
   
    """Load documents from a PDF file."""
    pdf_loader = PyMuPDFLoader(pdf_path)
    return pdf_loader.load()


#define encoder
def _define_text_splitter():

    """Define text splitting strategy for document chunking."""
    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name='cl100k_base',
        chunk_size = 512,
        chunk_overlap=100,
    )

#Data Chunking
def create_data_chunks(pdf_path:str) ->List[Document]:

    """Load and split documents into text chunks."""
    documents = _load_documents(pdf_path)
    text_splitter = _define_text_splitter()

    chunks = text_splitter.split_documents(documents)

    return chunks

#load embeding model
def create_embedding():
    
    """Create embedding model for vectorization."""
    return SentenceTransformerEmbeddings(model_name=EmbeddingConfig.MODEL_NAME)


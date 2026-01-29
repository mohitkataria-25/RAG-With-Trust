"""
Central configuration module.

Each class owns configuration for a single responsibility.
No logic. No imports from project code. Constants only.
"""


# =========================
# Embeddings / Ingest
# =========================
class EmbeddingConfig:
    """
    Configuration for embedding model used during ingestion.
    """
    MODEL_NAME = "BAAI/bge-base-en-v1.5"
    DEVICE = "cuda"  # "cpu" or "cuda"


# =========================
# Retrieval
# =========================
class RetrievalConfig:
    """
    Configuration for vector retrieval.
    """
    STRATEGY = "similarity"
    TOP_K = 3


# =========================
# Answer LLM
# =========================
class AnswerModelConfig:
    """
    Configuration for the main answer-generation LLM.
    """
    REPO_ID = "TheBloke/Llama-2-13B-chat-GGUF"
    MODEL_FILE = "llama-2-13b-chat.Q5_K_M.gguf"

    CONTEXT_SIZE = 4096
    GPU_LAYERS = 38

    TEMPERATURE = 0.2
    TOP_P = 0.95
    MAX_TOKENS = 512
    N_BATCHES = 38


# =========================
# Judge / Evaluation LLM
# =========================
class JudgeModelConfig:
    """
    Configuration for the judge/evaluation LLM.
    Deterministic by design.
    """
    REPO_ID = "TheBloke/Llama-2-7B-chat-GGUF"
    MODEL_FILE = "llama-2-7b-chat.Q4_K_M.gguf"

    CONTEXT_SIZE = 2048
    GPU_LAYERS = 20

    TEMPERATURE = 0.0
    TOP_P = 1.0
    MAX_TOKENS = 256
    N_BATCHES = 38


# =========================
# Pipeline-level config
# =========================
class PipelineConfig:
    """
    Configuration for pipeline orchestration.
    """
    PERSIST_DIRECTORY = "./vector_store"
    TOP_K = 3
    PDF_PATH = ""

# =========================
# Evaluate 
# =========================

class EvaluateConfig:
    """
    Configuration for evaluating the reponse.
    """
    MAX_TOKENS = 512,
    TOP_P = 0.95,
    TEMPERATURE = 0,
    TOP_P = 3

"""
config.py
---------
Centralised configuration loaded once at startup.
Fails immediately with a clear message if any required env var is missing —
rather than throwing a cryptic KeyError deep inside the pipeline.

Usage:
    from config import cfg

    cfg.groq_api_key
    cfg.pinecone_api_key
    cfg.pinecone_index
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Config:
    groq_api_key: str
    pinecone_api_key: str
    pinecone_index: str

    # RAG tuning knobs — change here, measured via evaluate_pipeline.py
    # Sizes are in characters (RecursiveCharacterTextSplitter), not tokens.
    # Phase 1 tuning (5 questions): 1000/k=5/fetch_k=20 scored Faithfulness 0.90,
    #   Answer Relevancy 0.88, Context Recall 0.60; chunk_size=500 gave 0.73 / 0.76 / 0.60.
    # Phase 2 (3 questions, results/ragas_summary.json) on this same config:
    #   1.00 / 0.69 / 1.00. Small samples; Context Recall is near 1.0 by construction
    #   because references are generated from the retrieved chunks. See README.
    chunk_size: int = 1000
    chunk_overlap: int = 100
    retriever_k: int = 5
    retriever_fetch_k: int = 20
    llm_temperature: float = 0.3
    llm_max_tokens: int = 1000
    embedding_model: str = "all-MiniLM-L6-v2"
    # Groq retired llama-3.3-70b-versatile (404 model_not_found, checked 4 Dec 2026).
    # Override with LLM_MODEL in .env; list what your key can use with client.models.list().
    llm_model: str = os.environ.get("LLM_MODEL", "openai/gpt-oss-120b")

    @classmethod
    def from_env(cls) -> "Config":
        required = ("GROQ_API_KEY", "PINECONE_API_KEY", "PINECONE_INDEX")
        missing = [k for k in required if not os.environ.get(k)]
        if missing:
            raise EnvironmentError(
                f"Missing required environment variables: {missing}\n"
                "Create a .env file with these keys. See README for details."
            )
        return cls(
            groq_api_key=os.environ["GROQ_API_KEY"],
            pinecone_api_key=os.environ["PINECONE_API_KEY"],
            pinecone_index=os.environ["PINECONE_INDEX"],
        )


# Module-level singleton — imported everywhere, validated once.
cfg = Config.from_env()

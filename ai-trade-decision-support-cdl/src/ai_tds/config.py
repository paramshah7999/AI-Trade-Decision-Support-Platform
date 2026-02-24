from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Paths
    artifact_dir: str = "./artifacts"
    data_path: str = "./data/sample.csv"

    # OpenAI
    openai_api_key: str | None = None
    openai_model: str = "gpt-5"
    openai_embedding_model: str = "text-embedding-3-small"

    # MLflow
    mlflow_tracking_uri: str = "file:./mlruns"
    experiment_name: str = "ai-tds"

    # Data / Modeling
    target_col: str = "target"  # binary: 0/1 (miss/hit)
    id_col: str = "id"
    time_col: str = "timestamp"

    # RAG
    rag_corpus_dir: str = "./data/rag_corpus"
    faiss_index_path: str = "./artifacts/faiss.index"
    faiss_meta_path: str = "./artifacts/faiss_meta.json"

    # Serving
    enable_llm: bool = True
    top_k_context: int = 5


settings = Settings()

from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent

ENV_PATH = PROJECT_DIR / ".env"
CONCEPT_CARD_DIR = PROJECT_DIR / "concept_cards"
DOCUMENT_DIR = PROJECT_DIR / "documents"
QUESTIONS_DIR = PROJECT_DIR / "questions"
SEEDS_DIR = PROJECT_DIR / "seeds"
TAXONOMY_DIR = PROJECT_DIR / "taxonomy"
RAW_RESPONSE_DIR = PROJECT_DIR / "teacher_responses" / "raw"
RAW_KNOWLEDGE_DIR = RAW_RESPONSE_DIR / "knowledge"
VECTOR_DB_DIR = PROJECT_DIR / "vector_db"

COLLECTION_NAME = "cooling_tower_knowledge"
EMBEDDING_MODEL_NAME = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
OLLAMA_MODEL_NAME = "gemma3:4b"
STUDENT_DEFAULT_MODEL = "gemma3:12b"
TEACHER_DEFAULT_MODELS = {
    "gpt": "gpt-4o-mini",
    "claude": "claude-sonnet-4.5",
    "gemini": "gemini-1.5-flash",
}


def create_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def create_vector_store(*, create_directory: bool = False):
    from langchain_chroma import Chroma

    if create_directory:
        VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)

    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(VECTOR_DB_DIR),
        embedding_function=create_embeddings(),
    )

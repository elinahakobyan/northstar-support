import json
import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PACKAGE_DIR.parent.parent
DB_PATH = Path(os.getenv("SUPPORT_DB_PATH", str(PACKAGE_DIR / "support.db")))
VECTOR_PATH = Path(os.getenv("SUPPORT_VECTOR_PATH", str(PACKAGE_DIR / "qdrant_data")))
MODEL_NAME = os.getenv("SUPPORT_CHAT_MODEL", "qwen3.5:2b")
EMBEDDING_MODEL = os.getenv("SUPPORT_EMBEDDING_MODEL", "embeddinggemma")
OPENAI_BASE_URL = os.getenv("SUPPORT_OPENAI_BASE_URL", "http://localhost:11434/v1")
OPENAI_API_KEY = os.getenv("SUPPORT_OPENAI_API_KEY", "ollama")


def customer_keys() -> dict[str, str]:
    return json.loads(os.getenv("SUPPORT_CUSTOMER_KEYS_JSON", "{}"))


def operator_key() -> str:
    return os.getenv("SUPPORT_OPERATOR_KEY", "")

import os
from dotenv import load_dotenv

load_dotenv()

CHROMA_DB_DIR = "db"

UPLOAD_DIR = "uploaded"

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100

DEFAULT_K = 4

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
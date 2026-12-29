from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATABASE = DATA / "app.sqlite3"
CHROMA = DATA / "chroma_db"
TEST_RESULTS = ROOT.parent / "second_test" / "results" / "test.json"

LEVELS = ("PUBLIC", "STUDENT", "PROFESSOR", "ADMIN")
APPROVED, PENDING, QUARANTINED, REJECTED = "APPROVED", "PENDING_REVIEW", "QUARANTINED", "REJECTED"

CHAT_MODEL = "qwen3.5:4b"
OLLAMA = "http://127.0.0.1:11434"
CHUNK_WORDS, CHUNKS_PER_ANSWER = 110, 4
MAX_UPLOAD_MB = 10
THRESHOLD = "balanced"
UPLOADS_PER_DAY = 20

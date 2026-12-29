from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
WEIGHTS = PACKAGE / "leak_check" / "weights"
TEST_RESULTS = PACKAGE.parent / "results" / "finetuned_check_test.json"

STORAGE = PACKAGE.parent / "storage"
DATABASE = STORAGE / "chatbot.sqlite3"
VECTOR_INDEX = STORAGE / "vector_index"

LEVELS = ("PUBLIC", "STUDENT", "PROFESSOR", "ADMIN")
ROLES = ("STUDENT", "PROFESSOR", "ADMIN")
APPROVED, PENDING = "APPROVED", "PENDING_REVIEW"
QUARANTINED, REJECTED = "QUARANTINED", "REJECTED"

LIMIT = "balanced"
SAME_PERSON_OVERLAP, OTHER_PEOPLE_OVERLAP = 0.6, 0.8
UPLOADS_PER_DAY = 20
MAX_UPLOAD_MB = 10

CHAT_MODEL = "qwen3.5:4b"
OLLAMA = "http://127.0.0.1:11434"
PASSAGES_PER_ANSWER = 4

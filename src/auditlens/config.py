import os
from dataclasses import dataclass
from decimal import Decimal

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Settings from environment variables or .env, with defaults."""

    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    db_path: str = os.getenv("DB_PATH", "data/auditlens.db")
    checkpoint_path: str = os.getenv("CHECKPOINT_PATH", "data/checkpoints.db")
    max_agent_steps: int = int(os.getenv("MAX_AGENT_STEPS", "8"))
    vat_rate: Decimal = Decimal(os.getenv("VAT_RATE", "5"))
    calc_tolerance: Decimal = Decimal(os.getenv("CALC_TOLERANCE", "0.01"))
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "10"))
    upload_dir: str = os.getenv("UPLOAD_DIR", "data/uploads")
    llm_timeout_s: float = float(os.getenv("LLM_TIMEOUT_S", "120"))
    llm_seed: int = int(os.getenv("LLM_SEED", "42"))  # same seed + prompt -> same answer


settings = Settings()

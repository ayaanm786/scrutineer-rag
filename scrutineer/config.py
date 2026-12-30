"""All settings in one place. Override any of them in a .env file, e.g. LLM_MODEL=qwen3:8b."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "data" / "pdfs"
INDEX_DIR = ROOT / "data" / "index"

# The 2026 regulations, latest issue of each section as of December 2026.
FIA_BASE = "https://www.fia.com/system/files/documents/fia_2026_f1_regulations_-_section_"
SECTIONS = {
    "A": ("General Provisions", FIA_BASE + "a_general_provisions_-_iss_03_-_2026-06-25.pdf"),
    "B": ("Sporting", FIA_BASE + "b_sporting_-_iss_09_-_2026-10-01.pdf"),
    "C": ("Technical", FIA_BASE + "c_technical_-_iss_21_-_2026-10-19.pdf"),
    "D": ("Financial - F1 Teams", FIA_BASE + "d_financial_-_f1_teams_-_iss_08_-_2026-10-01.pdf"),
    "E": (
        "Financial - PU Manufacturers",
        FIA_BASE + "e_financial_-_pu_manufacturers_-_iss_07_-_2026-10-19.pdf",
    ),
    "F": ("Operational", FIA_BASE + "f_operational_-_iss_11_-_2026-10-01.pdf"),
}
SEASON = 2026
# Ollama's own default port is 11434, so both can run. The name localhost costs 2 seconds per call
# on Windows, because it tries IPv6 first.
OLLAMA_URL = "http://127.0.0.1:11435/v1"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # Retrieval models (run locally on the CPU)
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"

    # Retrieval sizes
    candidates: int = 30  # taken from each of BM25 and dense search
    rerank_pool: int = 30  # how many fused results the cross-encoder scores
    top_k: int = 7  # passages given to the LLM
    rrf_k: int = 60  # rank fusion constant
    min_score: float = -7.0  # weaker passages are dropped; none left -> refuse without the LLM

    # Any OpenAI-compatible chat endpoint. By default the app runs its own Ollama server here.
    llm_base_url: str = OLLAMA_URL
    llm_model: str = "qwen3.5:4b"
    llm_api_key: str = "ollama"
    llm_max_tokens: int = 400
    llm_reasoning_effort: str = "none"  # no hidden thinking; leave empty if a provider rejects it
    llm_timeout: float = 180.0


settings = Settings()


def pdf_path(section: str) -> Path:
    return PDF_DIR / f"section_{section}.pdf"

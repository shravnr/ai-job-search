import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"


# OpenAI configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Model configurations
OPENAI_MODEL_MINI = "gpt-4o-mini"      
OPENAI_MODEL_STANDARD = "gpt-4o"       

# Cost tracking (per 1M tokens)
COST_PER_1M_TOKENS = {
    "gpt-4o-mini": {"input": 0.150, "output": 0.600},
    "gpt-4o": {"input": 2.50, "output": 10.00}
}

# Data configuration
JOBS_FILE = DATA_DIR / "jobs.jsonl"
MAX_JOBS_DEV = int(os.getenv("MAX_JOBS_DEV", "100000"))

# Search configuration
MAX_RESULTS = 15
EMBEDDING_DIM = 1536

# Token tracking
TOKEN_LOG_FILE = PROJECT_ROOT / "token_usage.json"
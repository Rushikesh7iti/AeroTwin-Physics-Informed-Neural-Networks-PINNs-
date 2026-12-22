
import sys
from pathlib import Path

# Locate the project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Locate the src directory
SRC_PATH = PROJECT_ROOT / "src"

# Add src to Python import path
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

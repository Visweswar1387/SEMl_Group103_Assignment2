"""Run the Flask application."""

import sys
from pathlib import Path

# Add the src package directory to the import path.
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from house_price_ml.api import create_app  # noqa: E402

if __name__ == "__main__":
    app = create_app()
    app.run(host="127.0.0.1", port=5000, debug=False)

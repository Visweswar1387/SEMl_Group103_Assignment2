"""Convenience wrapper to run the production Flask API from project root."""
from house_price_ml.api import create_app
if __name__ == "__main__":
    app = create_app()
    app.run(host="127.0.0.1", port=5000, debug=False)

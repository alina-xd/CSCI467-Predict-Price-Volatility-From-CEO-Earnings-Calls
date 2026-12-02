"""Download the pretrained DistilBERT once, so the embedding step runs offline.

    python -m src.final.download_assets

Saves data/raw/models/distilbert-base-uncased/ (tokenizer + weights, via save_pretrained).
"""
from src.config import MODEL_DIR, MODEL_NAME


def main():
    from transformers import AutoModel, AutoTokenizer

    if not (MODEL_DIR / "config.json").exists():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        AutoTokenizer.from_pretrained(MODEL_NAME).save_pretrained(MODEL_DIR)
        AutoModel.from_pretrained(MODEL_NAME).save_pretrained(MODEL_DIR)
    print("saved", MODEL_DIR)


if __name__ == "__main__":
    main()

import os
import zipfile
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

def build_ledgar_index(output_index_path="ledgar_index.faiss", output_embeddings_path="ledgar_embeddings.npy", output_csv_path="ledgar_clauses.csv", zip_path="ledgar_clauses.zip"):
    # Check if CSV exists, or extract from ZIP if available
    if not os.path.exists(output_csv_path) and os.path.exists(zip_path):
        print(f"Extracting {zip_path}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(os.path.dirname(output_csv_path) or '.')

    if os.path.exists(output_csv_path):
        print(f"Loading clauses from local file {output_csv_path}...")
        df = pd.read_csv(output_csv_path)
        clauses = df["clause_text"].dropna().tolist()
    else:
        print("Downloading LEDGAR dataset from HuggingFace...")
        from datasets import load_dataset
        dataset = load_dataset("lex_glue", "ledgar", split="train")
        clauses = dataset["text"]
        labels = [dataset.features["label"].int2str(l) for l in dataset["label"]]
        df = pd.DataFrame({
            "id": list(range(len(clauses))),
            "clause_text": clauses,
            "label": labels
        })
        df.to_csv(output_csv_path, index=False)

    # Encode using Sentence-Transformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    print("Encoding LEDGAR clauses...")
    embeddings = model.encode(clauses, convert_to_numpy=True, show_progress_bar=True)

    # Save embeddings for later use
    np.save(output_embeddings_path, embeddings)

    # Build FAISS index
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype('float32'))

    # Save index
    faiss.write_index(index, output_index_path)
    print("FAISS index and embeddings saved.")

if __name__ == "__main__":
    build_ledgar_index()


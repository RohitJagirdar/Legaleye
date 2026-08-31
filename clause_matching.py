import os
import zipfile
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np
import pandas as pd

class ClauseMatcher:
    def __init__(self, index_path='ledgar_index.faiss', embeddings_path='ledgar_embeddings.npy', csv_path='ledgar_clauses.csv', model_name='all-MiniLM-L6-v2', zip_path='ledgar_clauses.zip'):
        # Auto-extract CSV from ZIP if CSV doesn't exist
        if not os.path.exists(csv_path) and os.path.exists(zip_path):
            try:
                print(f"Extracting {zip_path}...")
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(os.path.dirname(csv_path) or '.')
            except Exception as e:
                print(f"Failed to extract {zip_path}: {e}")

        # Load the Sentence-Transformer model
        self.model = SentenceTransformer(model_name)

        # Load FAISS index if available
        if os.path.exists(index_path):
            self.index = faiss.read_index(index_path)
        else:
            self.index = None

        # Load LEDGAR embeddings if available
        if os.path.exists(embeddings_path):
            self.embeddings = np.load(embeddings_path)
        else:
            self.embeddings = None

        # Load LEDGAR clause texts and metadata from CSV
        if os.path.exists(csv_path):
            self.ledgar_df = pd.read_csv(csv_path)
        else:
            self.ledgar_df = pd.DataFrame(columns=["id", "clause_text", "label"])

    def match(self, clause, top_k=5):
        if self.index is None:
            return [{"id": -1, "text": "FAISS index not loaded or ready.", "distance": 0.0}]

        # Encode the input clause
        embedding = self.model.encode([clause], convert_to_numpy=True).astype('float32')

        # Search the FAISS index for top_k matches
        distances, indices = self.index.search(embedding, top_k)

        # Return a list of dictionaries with match info
        matches = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx in self.ledgar_df.index:
                clause_text = self.ledgar_df.loc[idx, "clause_text"]
            elif 0 <= idx < len(self.ledgar_df):
                clause_text = self.ledgar_df.iloc[idx]["clause_text"]
            else:
                clause_text = f"Clause #{idx}"

            matches.append({
                "id": int(idx),
                "text": clause_text,
                "distance": float(dist)
            })

        return matches


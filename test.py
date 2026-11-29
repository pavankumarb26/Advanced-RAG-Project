from app.model import embed

vector = embed("Testing embedding dimensions")

print("Embedding dimension:", len(vector))
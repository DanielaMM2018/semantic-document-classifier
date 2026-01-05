import numpy as np
import requests
from pymongo import MongoClient
from sklearn.metrics.pairwise import cosine_similarity
from PyPDF2 import PdfReader
import joblib
from collections import Counter

# -----------------------------
# CONFIGURACIÓN
# -----------------------------
LMSTUDIO_URL = "http://127.0.0.1:1234/v1/embeddings"
MODEL = "text-embedding-all-minilm-l6-v2-embedding"
MONGO_URI = "mongodb://admin:admin123@localhost:28000/"
DB_NAME = "minipro5_db"

CLASS_LABELS = ["Politics", "Sport", "Technology", "Entertainment", "Business"]
MODEL_PATH = "forest_model_minilm.pkl"

# -----------------------------
# CONEXIÓN Y MODELO
# -----------------------------
client = MongoClient(MONGO_URI)
db = client[DB_NAME]
embeddings_col = db["embeddings"]
documents_col = db["documents"]

model = joblib.load(MODEL_PATH)

# -----------------------------
# FUNCIONES AUXILIARES
# -----------------------------
def get_embedding(text):
    payload = {"model": MODEL, "input": text}
    response = requests.post(LMSTUDIO_URL, json=payload)
    data = response.json()
    return data["data"][0]["embedding"]

def chunk_text(text, chunk_size=500, overlap=100):
    words = text.split()
    for i in range(0, len(words), chunk_size - overlap):
        yield " ".join(words[i:i + chunk_size])

# -----------------------------
# EVALUAR DOCUMENTO TEST
# -----------------------------

def evaluar_documento(ruta_pdf):
    # Leer texto del PDF
    reader = PdfReader(ruta_pdf)
    texto = ""
    for page in reader.pages:
        texto += page.extract_text() or ""

    # Calcular embeddings de chunks
    chunk_embeddings = []
    for chunk in chunk_text(texto):
        emb = np.array(get_embedding(chunk))
        chunk_embeddings.append(emb)

    # Clasificación por mayoría de chunks
    total_probabilities = np.zeros(len(CLASS_LABELS))
    predictions = []

    for emb in chunk_embeddings:
        probs = model.predict_proba(emb.reshape(1, -1))[0]
        pred = np.argmax(probs)
        predictions.append(pred)
        total_probabilities += probs

    final_category = CLASS_LABELS[max(Counter(predictions), key=Counter(predictions).get)]
    print(f"\n🧩 Categoría del documento test: {final_category}")

    # Obtener todos los documentos de la misma categoría
    same_cat_docs = list(documents_col.find({"category": final_category}))
    if not same_cat_docs:
        print("⚠️ No hay documentos en la base de la misma categoría.")
        return

    # Obtener embeddings relacionados
    similarities = []
    test_avg_embedding = np.mean(chunk_embeddings, axis=0).reshape(1, -1)

    for doc in same_cat_docs:
        doc_index = doc["index"]
        doc_name = doc["filename"]

        # Buscar todos los embeddings de ese documento
        doc_embeddings = list(embeddings_col.find({"filename_index": doc_index}))
        if not doc_embeddings:
            continue

        # Promedio de embeddings del documento
        doc_avg_embedding = np.mean([np.array(d["embedding"]) for d in doc_embeddings], axis=0).reshape(1, -1)

        # Similaridad coseno con el test
        sim = cosine_similarity(test_avg_embedding, doc_avg_embedding)[0][0]
        similarities.append((doc_name, sim))

    # Ordenar de mayor a menor similitud
    similarities.sort(key=lambda x: x[1], reverse=True)

    print("\n🔍 Documentos más similares:")
    for name, sim in similarities[:5]:
        print(f" - {name}: similitud = {sim:.4f}")

    most_similar = similarities[0]
    print(f"\n✅ Documento más parecido a 'test' es: '{most_similar[0]}' con similitud {most_similar[1]:.4f}")



# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    ruta_test = "data/test.pdf"
    evaluar_documento(ruta_test)

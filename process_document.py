import requests
from pymongo import MongoClient
import numpy as np
import uuid
import joblib
from collections import Counter


# -----------------------------
# 1️⃣ Configuración
# -----------------------------
LMSTUDIO_URL = "http://127.0.0.1:1234/v1/embeddings"
MODEL = "text-embedding-all-minilm-l6-v2-embedding"
MONGO_URI = "mongodb://admin:admin123@localhost:28000/"
DB_NAME = "minipro5_db"
SUPERPOSITION_CHUNK = 100
CHUNK_SIZE = 200

# === Contadores globales ===
document_counter = 0
filename_index = 0

# Clases del modelo (oinciden con el orden de entrenamiento)
CLASS_LABELS = [
    "Politics",
    "Sport",
    "Technology",
    "Entertainment",
    "Business"
]

# -----------------------------
# Cargar modelo entrenado
# -----------------------------
MODEL_PATH = "forest_model_minilm.pkl"

print("Cargando modelo entrenado...")
model = joblib.load(MODEL_PATH)
print("Modelo cargado correctamente.")


# -----------------------------
# 2️⃣ Conectar a MongoDB
# -----------------------------
client = MongoClient(MONGO_URI)
db = client[DB_NAME]
embeddings_col = db["embeddings"]
documents_col = db["documents"]

# -----------------------------
# 3️⃣ Función para obtener embeddings
# -----------------------------
def get_embedding(text):
    payload = {
        "model": MODEL,
        "input": text
    }
    response = requests.post(LMSTUDIO_URL, json=payload)
    data = response.json()
    return data["data"][0]["embedding"]

# -----------------------------
# 4️⃣ Dividir texto en chunks
# -----------------------------
def chunk_text(text):
    words = text.split()
    # for i in range(0, len(words), CHUNK_SIZE):
    for i in range(0, len(words), CHUNK_SIZE - SUPERPOSITION_CHUNK):
        yield " ".join(words[i:i + CHUNK_SIZE])

# -----------------------------
# 5️⃣ Procesar documento
# -----------------------------
def procesar_documento(documento_texto, titulo):
    global document_counter, filename_index

    # Si es un nuevo documento, actualiza los contadores
    document_counter += 1
    filename_index = document_counter
    chunk_ids = []
    chunk_index = 0

    for chunk in chunk_text(documento_texto):
        
        embedding = get_embedding(chunk)
        chunk_id = str(uuid.uuid4())  # ID único

        embeddings_col.insert_one({
            "_id": chunk_id,
            "titulo": titulo,
            "filename_index": filename_index,      # igual para todo el documento
            "chunk_index": chunk_index,            # se incrementa por chunk globalmente
            "texto": chunk,
            "embedding": embedding,
            "embedding_model_id": MODEL
        })
        chunk_ids.append(chunk_id)
        chunk_index += 1

    # === Clasificación del documento ===
    total_probabilities = np.zeros(len(CLASS_LABELS))
    predictions = []

    for chunk_id in chunk_ids:
        record = embeddings_col.find_one({"_id": chunk_id})
        emb = np.array(record["embedding"]).reshape(1, -1)
        probs = model.predict_proba(emb)[0]
        pred = np.argmax(probs)
        # print("probs = ", probs)
        # print("pred = ", pred)
        predictions.append(pred)
        total_probabilities += probs

    counting = Counter(predictions)
    final_category = CLASS_LABELS[max(counting, key=counting.get)]

    # Calcular longitud en palabras del documento
    word_length = len(documento_texto.split())

    # Guardar documento original y relación con chunks
    documents_col.insert_one({
        # "_id": document_counter,
        "index": document_counter,                # contador por documento
        "filename": titulo,
        "category": final_category,
        "superposition_chunk": SUPERPOSITION_CHUNK,
        "chunks_size": CHUNK_SIZE,
        "word_length": word_length
    })
    print(f"Documento '{titulo}' es '{final_category}', procesado y guardado con {len(chunk_ids)} chunks.")

# -----------------------------
# 6️⃣ Ejemplo de uso
# -----------------------------
import os
from PyPDF2 import PdfReader

if __name__ == "__main__":
    carpeta = "data"

    # Listar todos los archivos en la carpeta
    archivos = [f for f in os.listdir(carpeta) if f.endswith((".pdf"))]

    if not archivos:
        print("No se encontraron archivos en la carpeta data/")
    else:
        for archivo in archivos:
            ruta = os.path.join(carpeta, archivo)

            try:
                # Leer texto según tipo de archivo
                if archivo.endswith(".pdf"):
                    reader = PdfReader(ruta)
                    texto = ""
                    for page in reader.pages:
                        texto += page.extract_text() or ""  # Maneja páginas sin texto

                # Procesar documento
                titulo = os.path.splitext(archivo)[0]  # nombre sin extensión
                procesar_documento(texto, titulo)

            except Exception as e:
                print(f"Error al procesar {archivo}: {e}")


import numpy as np
import pandas as pd
import requests
from pymongo import MongoClient
from sklearn.metrics.pairwise import cosine_similarity
import joblib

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
# FUNCIONES
# -----------------------------
def get_embedding(text):
    payload = {"model": MODEL, "input": text}
    response = requests.post(LMSTUDIO_URL, json=payload)
    data = response.json()
    return np.array(data["data"][0]["embedding"])

def evaluar_prompt(prompt):
    print(f"\n Prompt recibido: {prompt}")

    # 1️⃣ Obtener embedding del prompt
    emb_prompt = get_embedding(prompt).reshape(1, -1)

    # 2️⃣ Clasificar la categoría del prompt
    probs = model.predict_proba(emb_prompt)[0]
    pred = np.argmax(probs)
    final_category = CLASS_LABELS[pred]
    print(f"Categoría estimada: {final_category}")

    # 3️⃣ Buscar documentos con esa categoría
    same_cat_docs = list(documents_col.find({"category": final_category}))
    if not same_cat_docs:
        print("No hay documentos en esa categoría.")
        return

    # 4️⃣ Calcular similitud (media y máximo) entre el prompt y los chunks
    results = []
    for doc in same_cat_docs:
        doc_index = doc["index"]
        doc_name = doc["filename"]

        doc_embeddings = list(embeddings_col.find({
            "filename_index": doc_index,
            "titulo": doc_name
        }))

        if not doc_embeddings:
            continue

        chunk_embs = np.array([d["embedding"] for d in doc_embeddings])
        sims = cosine_similarity(emb_prompt, chunk_embs)[0]

        mean_sim = np.mean(sims)
        max_sim = np.max(sims)

        results.append({
            "doc": doc_name,
            "mean": mean_sim,
            "max": max_sim
        })

    if not results:
        print("No se encontraron embeddings para comparar.")
        return

    df = pd.DataFrame(results)

    # 5️⃣ Ranking combinado: media → top n → máximo → top k
    n, k = 10, 5
    top_n = df.nlargest(n, "mean")
    top_k = top_n.nlargest(k, "max")

    # 6️⃣ Mostrar resultados
    for _, row in top_k.iterrows():
        print(f" - {row['doc']}: mean={row['mean']*100:.2f}%, max={row['max']*100:.2f}%")

    best = top_k.iloc[0]

    return best

    # return {
    #             "categoria": final_category,
    #             "mejores_documentos": top_k.to_dict(orient="records")
    #         }

# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    prompt = input("Escribe tu consulta: ")
    evaluar_prompt(prompt)

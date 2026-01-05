# Semantic Document Classifier — Clasificación Semántica de Documentos con NLP

## 📌 Descripción general

**Semantic Document Classifier** es un sistema completo de **clasificación y recuperación semántica de documentos** basado en *embeddings*, *Machine Learning* y *bases de datos NoSQL*. El proyecto permite:

* Clasificar textos y documentos en **5 categorías temáticas**.
* Buscar documentos relevantes a partir de una consulta en lenguaje natural.
* Exponer la funcionalidad mediante una **API REST**.
* Ejecutar toda la infraestructura de forma reproducible usando **Docker**.

El sistema está pensado como un **pipeline end-to-end**, desde la ingesta de documentos hasta la consulta vía API.

---

## 🗂️ Categorías del proyecto

El modelo clasifica los textos en las siguientes categorías:

* **Politics**
* **Sport**
* **Technology**
* **Entertainment**
* **Business**

Los documentos de entrenamiento (`Document 0.pdf` a `Document 24.pdf`) están distribuidos de la siguiente manera:

| Categoría     | Documentos     |
| ------------- | -------------- |
| Politics      | 0, 1, 6, 9, 13 |
| Sport         | 2, 10, 14, 19  |
| Technology    | 3, 8, 15, 20   |
| Entertainment | 4, 12, 16, 18  |
| Business      | 5, 7, 11, 17   |

---

## 🧠 Arquitectura del sistema

El proyecto se compone de **dos flujos principales**:

1. **Ingesta y clasificación de documentos** (PDFs)
2. **Consulta semántica de texto libre**

### Pipeline general

```
PDFs / Texto
    ↓
Chunking con solapamiento
    ↓
Embeddings (LM Studio - MiniLM)
    ↓
Modelo ML (Random Forest)
    ↓
MongoDB (embeddings + metadata)
    ↓
Búsqueda por similitud (cosine similarity)
    ↓
API REST (FastAPI)
```

---

## 📁 Estructura del proyecto

```
semantic-document-classifier/
│
├── data/                   # PDFs de entrenamiento y prueba
├── models/                 # Modelos entrenados (.pkl)
├── logs/                   # Logs de ejecución
├── scripts/                # Scripts auxiliares
│
├── process_document.py     # Ingesta y procesamiento de documentos
├── evaluations.py          # Evaluación de consultas (texto libre)
├── evaluations_b.py        # Evaluación basada en documento PDF
├── api.py                  # API REST con FastAPI
├── docker-compose.yml      # Infraestructura (MongoDB + Mongo Express)
├── requirements.txt        # Dependencias del proyecto
└── README.md
```

---

## 📄 Descripción de los archivos principales

### `process_document.py`

Pipeline de **ingesta de documentos**:

* Lectura de archivos PDF
* División del texto en *chunks* solapados
* Generación de embeddings usando **LM Studio**
* Clasificación de cada chunk con un modelo **Random Forest**
* Asignación de categoría final por votación mayoritaria
* Almacenamiento en MongoDB:

  * Colección `embeddings`
  * Colección `documents`

---

### `evaluations.py`

Motor de **consulta semántica**:

* Recibe un texto de entrada (prompt)
* Genera su embedding
* Predice la categoría del texto
* Recupera documentos de la misma categoría
* Calcula similitud coseno (media y máxima)
* Devuelve un ranking de documentos más relevantes

---

### `evaluations_b.py`

Evaluación **offline** basada en un documento PDF de prueba:

* Clasifica `test.pdf`
* Busca documentos similares dentro de la misma categoría
* Devuelve el documento más cercano semánticamente

---

### `api.py`

Servicio **API REST** implementado con FastAPI:

* Endpoint principal: `POST /consulta`
* Entrada: texto libre
* Salida: categoría estimada y documento más relevante
* Internamente utiliza la lógica de `evaluations.py`

---

## 🐳 Infraestructura con Docker

El proyecto utiliza **Docker Compose** para levantar los servicios necesarios:

* **MongoDB** (base de datos de embeddings y documentos)
* **Mongo Express** (interfaz web para administración)

### Levantar servicios

```bash
docker-compose up -d
```

* MongoDB: `localhost:28000`
* Mongo Express: `http://localhost:8081`

---

## 🚀 Tecnologías utilizadas

* Python 3.11
* FastAPI
* MongoDB
* Docker & Docker Compose
* Scikit-learn
* NumPy / Pandas
* LM Studio (MiniLM embeddings)

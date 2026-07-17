# 🗳️ Smart Voter Assistant (OCR & Hybrid-RAG)

A powerful, two-part automation system designed to extract voter details from raw Electoral Roll PDFs and create an AI-powered Search Assistant.

The system uses a **Hybrid Architecture**: it smartly routes profile lookups to a semantic **Vector Database (Chroma DB)** and analytical questions to an **In-Memory SQL Database (SQLite)** for mathematically perfect calculations.

---

## 🏗️ How the Whole System Works

The project is split into two independent steps:

```
[ Step 1: Raw PDF ] ──> (Vision OCR Script) ──> [ output/voters.json ]
                                                       │
                                                       ▼
[ Step 2: RAG Assistant App ] <────────────────────────┘
         │
         ├─── (Profile Match Lookup) ──> [ Chroma DB Vector Store ]
         └─── (Mathematical / Counts) ──> [ In-Memory SQLite RAM Table ]

```

### 📋 Phase 1: The Vision OCR Parser (`ocr_script.py`)

1. Reads the local `voters.pdf` file page by page.
2. Renders each page into a high-quality (300 DPI) image using **PyMuPDF**.
3. Encodes the image into a Base64 string and sends it to **Groq's Llama 4 Scout Vision model**.
4. The model automatically skips photos or empty boxes, extracts all text fields, and saves them into a structured `output/voters.json` file.

### 🔍 Phase 2: The Hybrid-RAG Search Assistant (`voter_rag.py`)

* **Building vectors:** Converts every voter row inside your JSON into a descriptive text string, gets a 1024-dimensional semantic meaning array from the **Jina AI API**, and stores it inside **Chroma DB**.
* **Smart Query Routing:** When you enter a question, the application automatically reviews it:
* **Analytical Mode:** If words like *how many, total, count, average* are found, it drops the JSON into an in-memory **SQLite** table. Groq writes a raw SQL query on the fly, executes it directly in RAM, and prints a 100% precise count.
* **Semantic Mode:** For searches like *"Get details about Nithya"*, it queries the **Chroma Vector Database** to pull the closest profile records, which Groq then turns into a helpful, conversational answer.



---

## 🛠️ Required Third-Party Packages

Run the following command in your terminal to install the necessary tools before executing your scripts:

```bash
# Recommended if using uv:
uv add pymupdf requests chromadb groq python-dotenv streamlit onnxruntime==1.19.2

# Standard pip installation fallback:
pip install pymupdf requests chromadb groq python-dotenv streamlit onnxruntime==1.19.2

```

### Why we need these packages:

* **`pymupdf` (`fitz`)**: Converts heavy PDF document pages into high-resolution images for image-based text analysis.
* **`chromadb`**: A light, locally stored database built to organize machine learning text vectors.
* **`groq`**: Connects to ultra-low latency Llama open-source models for visual processing and answering text requests.
* **`requests`**: Handles cloud internet requests to exchange raw text blocks for numerical embeddings via Jina AI.
* **`python-dotenv`**: Keeps secret API authentication tokens safe inside a dedicated text file instead of exposing them inside the source code.

---

## 🚀 Step-by-Step Setup Guide

### 1. Configure Secret Keys

Create a new file named `.env` in the main folder of your workspace and insert your access credentials:

```env
GROQ_API_KEY=gsk_your_actual_key_here
JINA_API_KEY=jina_your_actual_key_here

```

### 2. Run the Vision Extractor

Place your source PDF named `voters.pdf` into your root directory and execute your parsing file:

```bash
python ocr_script.py

```

*This outputs a clean `voters.json` record file inside a new `output/` folder.*

### 3. Run the Smart Search Assistant

Launch the main application to start testing your queries:

```bash
python voter_rag.py

```

*(Optional)* If you set up a web layout interface file using Streamlit, boot it up using:

```bash
uv run streamlit run app.py

```
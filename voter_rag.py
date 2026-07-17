import os
import json
import requests
import sqlite3
import chromadb
from dotenv import load_dotenv
from groq import Groq

# ==========================================
# Configuration & Setup
# ==========================================
INPUT_JSON = os.path.join("output", "voters.json")
CHROMA_DB_DIR = "chroma_db"
COLLECTION_NAME = "voter_records"

# Models
GROQ_MODEL = "llama-3.3-70b-versatile"
JINA_MODEL = "jina-embeddings-v3"

# Load environment variables
load_dotenv()
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
JINA_API_KEY = os.getenv("JINA_API_KEY")

# Initialize Chroma DB
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)

# ==========================================
# Helper: Check and Build SQLite Database
# ==========================================
def query_via_sql(user_query: str) -> str:
    """Loads JSON into an in-memory SQL DB, and uses Groq to write and run a SQL query."""
    if not os.path.exists(INPUT_JSON):
        return "Error: Database JSON not found."
        
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        voters = json.load(f)
        
    # Create an in-memory SQL Database
    conn = sqlite3.connect(":memory:")
    cursor = conn.cursor()
    
    # Create Table
    cursor.execute("""
        CREATE TABLE voters (
            serial_number TEXT,
            epic_number TEXT,
            name TEXT,
            father_name TEXT,
            house_number TEXT,
            age INTEGER,
            gender TEXT
        )
    """)
    
    # Insert Data
    for v in voters:
        # Standardize gender to uppercase for query reliability
        gender_clean = str(v.get("gender", "")).strip().upper()
        if gender_clean.startswith("M"):
            gender_clean = "MALE"
        elif gender_clean.startswith("F"):
            gender_clean = "FEMALE"
            
        cursor.execute(
            "INSERT INTO voters VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                str(v.get("serial_number", "")),
                str(v.get("epic_number", "")),
                str(v.get("name", "")),
                str(v.get("father_name", "")),
                str(v.get("house_number", "")),
                int(v.get("age", 0)) if str(v.get("age", 0)).isdigit() else 0,
                gender_clean
            )
        )
    conn.commit()

    # Step 1: Ask LLM to generate the SQL Query based on the natural language request
    sql_prompt = (
        "You are a SQL expert. Generate a single SQLite SQL query to answer the user's question.\n"
        "Table name is: voters\n"
        "Columns: serial_number (TEXT), epic_number (TEXT), name (TEXT), father_name (TEXT), house_number (TEXT), age (INTEGER), gender (TEXT)\n\n"
        "Important Guidelines:\n"
        "- When checking gender, remember they are normalized to 'MALE' and 'FEMALE'.\n"
        "- Return ONLY the raw SQL query string. Do not wrap it in markdown block quotes or use ```sql. Just the query.\n\n"
        f"Question: {user_query}"
    )
    
    try:
        response = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": sql_prompt}],
            temperature=0.0
        )
        sql_query = response.choices[0].message.content.strip()
        
        # Strip code formatting if LLM still added it
        if sql_query.startswith("```"):
            sql_query = sql_query.split("\n")[1] if "\n" in sql_query else sql_query
            sql_query = sql_query.replace("```", "").strip()
            
        # Step 2: Execute the query
        cursor.execute(sql_query)
        rows = cursor.fetchall()
        
        # Step 3: Ask LLM to format the raw database results nicely for the user
        format_prompt = (
            f"You are a helpful database assistant. Based on the SQL Query run: `{sql_query}`\n"
            f"And the returned result rows: {rows}\n"
            f"Answer the user's original question: '{user_query}' clearly."
        )
        final_response = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": format_prompt}],
            temperature=0.0
        )
        conn.close()
        return final_response.choices[0].message.content
        
    except Exception as e:
        conn.close()
        return f"SQL Analytics Pipeline error: {e}"

# ==========================================
# Jina API Embeddings Helper
# ==========================================
def get_jina_embeddings(texts: list, task: str = "retrieval.passage") -> list:
    if not JINA_API_KEY:
        raise ValueError("Missing JINA_API_KEY in environment or .env file.")
        
    url = "https://api.jina.ai/v1/embeddings"

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {JINA_API_KEY}"
    }
    formatted_input = [{"text": t} for t in texts]
    data = {
        "model": JINA_MODEL,
        "task": task,
        "dimensions": 1024,
        "input": formatted_input
    }
    response = requests.post(url, headers=headers, json=data)
    response.raise_for_status()
    return [item["embedding"] for item in response.json()["data"]]

# ==========================================
# 1. Pipeline: Load JSON and Populate Vector DB
# ==========================================
def build_rag_system():
    if not os.path.exists(INPUT_JSON):
        print(f"Error: {INPUT_JSON} not found. Please run your OCR extractor script first!")
        return

    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        voters = json.load(f)

    print(f"Loaded {len(voters)} voter records from '{INPUT_JSON}'")
    print("Formatting records into search-optimized text blocks...")

    documents = []
    ids = []
    metadatas = []

    for i, voter in enumerate(voters):
        profile_text = (
            f"Voter: {voter.get('name', '')}. "
            f"Father: {voter.get('father_name', '')}. "
            f"EPIC ID: {voter.get('epic_number', '')}. "
            f"Serial No: {voter.get('serial_number', '')}. "
            f"House No: {voter.get('house_number', '')}. "
            f"Gender: {voter.get('gender', '')}, Age: {voter.get('age', 0)}."
        )
        documents.append(profile_text)
        ids.append(str(i))
        metadatas.append({
            "epic_number": str(voter.get("epic_number", "")),
            "house_number": str(voter.get("house_number", ""))
        })

    print(f"Requesting embeddings from Jina API for {len(documents)} items...")
    
    batch_size = 100
    all_embeddings = []
    
    for i in range(0, len(documents), batch_size):
        batch_docs = documents[i:i + batch_size]
        print(f"  -> Vectorizing batch {i // batch_size + 1} ({len(batch_docs)} records)...")
        batch_embeddings = get_jina_embeddings(batch_docs, task="retrieval.passage")
        all_embeddings.extend(batch_embeddings)

    print("Writing records and vectors to persistent Chroma DB...")
    collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)
    collection.upsert(
        ids=ids,
        embeddings=all_embeddings,
        metadatas=metadatas,
        documents=documents
    )
    print("Chroma DB successfully synchronized and saved.")

# ==========================================
# 2. Pipeline: Query Vector DB and Run LLM Chat (With Auto Routing)
# ==========================================
def query_rag_system(user_query: str):
    # STEP A: Check if the question is an analytical / counting / numerical query
    analytical_keywords = ["how many", "total", "count", "average", "sum", "percentage", "ratio", "oldest", "youngest", "number of"]
    is_analytical = any(keyword in user_query.lower() for keyword in analytical_keywords)
    
    if is_analytical:
        print("[System Routing]: Analytical query detected. Processing via Structured SQL Engine...")
        return query_via_sql(user_query)
        
    print("[System Routing]: Profile match query detected. Processing via Jina Vector Search...")
    collection = chroma_client.get_collection(name=COLLECTION_NAME)
    query_vector = get_jina_embeddings([user_query], task="retrieval.query")
    
    results = collection.query(query_embeddings=query_vector, n_results=100)
    retrieved_docs = results['documents'][0]
    context_str = "\n".join(retrieved_docs)

    system_prompt = (
        "You are an analytical, highly precise assistant specializing in Indian Electoral Roll verification.\n"
        "Your sole task is to answer user queries using ONLY the provided voter context below.\n\n"
        "STRICT COMPLIANCE RULES:\n"
        "1. GROUND TRUTH ONLY: Answer strictly using the facts present in the Context. If the answer cannot be "
        "derived directly from the provided text, respond with: 'Information not found in the indexed dataset.'\n"
        "2. ZERO HALLUCINATION: Never make up or guess any EPIC IDs, Serial Numbers, or House Numbers. These must be exact.\n"
        "3. FORMATTING: Present voter details in a clean format when returning specific profiles.\n"
        "4. Stay objective and direct."
    )

    try:
        response = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context:\n{context_str}\n\nQuestion: {user_query}"}
            ],
            temperature=0.0
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Query failure: {e}"

# ==========================================
# Execution Entrypoint
# ==========================================
if __name__ == "__main__":
    # Note: If your chroma_db is already built, you can safely comment build_rag_system() out.
    # build_rag_system()
    
    print("\n" + "="*50)
    print("Voter Hybrid-RAG Search Assistant Online (Type 'exit' to close)")
    print("="*50)
    
    while True:
        query = input("\nAsk a question: ")
        if query.strip().lower() in ['exit', 'quit']:
            break
        if not query.strip():
            continue
            
        answer = query_rag_system(query)
        print(f"\n[Answer]:\n{answer}")
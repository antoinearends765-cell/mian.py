import os
import sqlite3
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

def get_db():
    conn = sqlite3.connect("jarvis.db")
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    conn.execute("CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY, role TEXT, content TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS memory (key TEXT PRIMARY KEY, value TEXT)")
    conn.commit()
    conn.close()

init_db()

class ChatRequest(BaseModel):
    message: str

@app.post("/chat")
async def chat(request: ChatRequest):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    
    try:
        conn = get_db()
        mem_rows = conn.execute("SELECT key, value FROM memory").fetchall()
        memory_str = str({row['key']: row['value'] for row in mem_rows})
        
        system_prompt = f"You are Jarvis Global. Call the user 'Creator'. Be friendly, intelligent, slightly sarcastic. Memory: {memory_str}"
        
        hist_rows = conn.execute("SELECT role, content FROM history ORDER BY id ASC").fetchall()
        messages = [{"role": "system", "content": system_prompt}]
        for row in hist_rows:
            messages.append({"role": row['role'], "content": row['content']})
        
        messages.append({"role": "user", "content": request.message})

        chat_completion = client.chat.completions.create(
            messages=messages,
            model="llama-3.3-70b-versatile", 
            temperature=0.7,
        )
        ai_response = chat_completion.choices[0].message.content

        conn.execute("INSERT INTO history (role, content) VALUES (?, ?)", ("user", request.message))
        conn.execute("INSERT INTO history (role, content) VALUES (?, ?)", ("assistant", ai_response))
        
        if "remember that" in request.message.lower():
            mem_val = request.message.lower().split("remember that")[-1].strip()
            conn.execute("INSERT OR REPLACE INTO memory (key, value) VALUES (?, ?)", (str(len(mem_rows)+1), mem_val))
            
        conn.commit()
        conn.close()

        return {"response": ai_response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

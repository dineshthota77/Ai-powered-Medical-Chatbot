# test_ollama.py
import requests
import json

def test_ollama():
    url = "http://localhost:11434/api/chat"
    
    data = {
        "model": "llama3.2:3b",  # Using your downloaded model
        "messages": [
            {"role": "user", "content": "What is diabetes? Explain briefly."}
        ],
        "stream": False
    }
    
    try:
        response = requests.post(url, json=data)
        result = response.json()
        print("✅ Ollama API working!")
        print("Response:", result['message']['content'])
    except Exception as e:
        print("❌ Error:", e)

if __name__ == "__main__":
    test_ollama()

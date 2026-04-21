import chromadb
import os
from sentence_transformers import SentenceTransformer

def test_database():
    print("🔍 Testing database content...")
    
    # Connect to database
    storage_path = os.path.join(os.getcwd(), "medical_chatbot_data")
    client = chromadb.PersistentClient(path=storage_path)
    collection = client.get_collection("medical_textbook")
    
    print(f"📊 Total chunks: {collection.count()}")
    
    # Get random sample of content
    sample = collection.get(limit=10, include=['documents', 'metadatas'])
    
    print("\n📋 Sample content from your textbook:")
    for i, (doc, meta) in enumerate(zip(sample['documents'], sample['metadatas'])):
        print(f"\n--- Sample {i+1} (Page {meta['page']}) ---")
        print(doc[:200] + "...")
    
    # Test search for common words
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    test_terms = ["diabetes", "blood", "heart", "disease", "treatment", "patient"]
    
    print(f"\n🔍 Testing searches for common medical terms:")
    for term in test_terms:
        query_embedding = embedding_model.encode([term])
        results = collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=3,
            include=['documents', 'metadatas', 'distances']
        )
        
        best_match = results['documents'][0][0] if results['documents'][0] else "No matches"
        best_score = 1 - results['distances'][0][0] if results['distances'][0] else 0
        
        print(f"   '{term}': Best relevance {best_score:.3f} - {best_match[:100]}...")

if __name__ == "__main__":
    test_database()

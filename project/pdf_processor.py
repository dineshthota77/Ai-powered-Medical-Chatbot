import PyPDF2
import re
import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
from sentence_transformers import SentenceTransformer
import chromadb
from typing import List, Dict

class PDFProcessor:
    def __init__(self, collection_name: str = "medical_textbook"):
        # Avoid printing emojis on Windows consoles that default to a non-UTF8 codepage.
        print("Initializing PDF Processor...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Create persistent storage directory relative to this file,
        # so terminal cwd changes do not break database location.
        base_dir = os.path.dirname(os.path.abspath(__file__))
        storage_path = os.path.join(base_dir, "medical_chatbot_data")
        os.makedirs(storage_path, exist_ok=True)
        print(f"Data will be stored permanently in: {storage_path}")
        
        # Use persistent ChromaDB client
        self.chroma_client = chromadb.PersistentClient(path=storage_path)
        
        # Create or get collection
        try:
            self.collection = self.chroma_client.get_collection(collection_name)
            print("Connected to existing permanent database")
            # Check how many chunks already exist
            existing_count = self.collection.count()
            print(f"Found {existing_count} existing chunks in database")
        except:
            self.collection = self.chroma_client.create_collection(collection_name)
            print("Created new permanent database")
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from ALL pages of PDF file"""
        print("Starting FULL PDF text extraction...")
        text = ""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                total_pages = len(pdf_reader.pages)
                print(f"PDF has {total_pages} pages - Processing ALL pages")
                
                for page_num, page in enumerate(pdf_reader.pages):
                    # Show progress every 25 pages
                    if page_num % 25 == 0:
                        progress = ((page_num + 1) / total_pages) * 100
                        print(f"   Processing page {page_num + 1}/{total_pages} ({progress:.1f}%)")
                    
                    try:
                        page_text = page.extract_text()
                        text += f"\n--- Page {page_num + 1} ---\n{page_text}"
                    except Exception as e:
                        print(f"   Warning: Could not extract text from page {page_num + 1}: {e}")
                        continue
                
                print(f"Extracted text from all {total_pages} pages!")
                        
        except Exception as e:
            print(f"Error reading PDF: {e}")
            return ""
        return text
    
    def clean_text(self, text: str) -> str:
        """Clean and preprocess text"""
        print("Cleaning text...")
        
        # Remove excessive whitespace
        text = re.sub(r'\n+', '\n', text)
        text = re.sub(r' +', ' ', text)
        
        # Remove special characters but keep medical terms and symbols
        text = re.sub(r'[^\w\s\.\,\;\:\-\(\)\%\°\+\=\<\>\/\[\]]', '', text)
        
        # Remove very short lines (likely headers/footers)
        lines = text.split('\n')
        cleaned_lines = [line.strip() for line in lines if len(line.strip()) > 10]
        
        cleaned_text = '\n'.join(cleaned_lines)
        print(f"Cleaned text: {len(cleaned_text):,} characters")
        
        return cleaned_text.strip()
    
    def chunk_text(self, text: str, chunk_size: int = 600, overlap: int = 100) -> List[Dict]:
        """Split text into overlapping chunks"""
        print("Creating text chunks...")
        words = text.split()
        chunks = []
        
        print(f"Total words in textbook: {len(words):,}")
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            chunk_text = ' '.join(chunk_words)
            
            # Extract page number from chunk for metadata
            page_matches = re.findall(r'--- Page (\d+) ---', chunk_text)
            page_num = int(page_matches[0]) if page_matches else 1
            
            # Clean the chunk (remove page markers)
            clean_chunk = re.sub(r'--- Page \d+ ---', '', chunk_text).strip()
            
            # Only keep substantial chunks
            if len(clean_chunk) > 100:
                chunks.append({
                    'text': clean_chunk,
                    'page': page_num,
                    'chunk_id': len(chunks),
                    'word_count': len(clean_chunk.split())
                })
            
            # Show progress every 200 chunks
            if len(chunks) % 200 == 0 and len(chunks) > 0:
                print(f"   Created {len(chunks)} chunks so far...")
        
        print(f"Created {len(chunks)} chunks from all pages")
        return chunks
    
    def process_and_store_pdf(self, pdf_path: str, force_reprocess: bool = False):
        """Complete pipeline: extract, chunk, embed, and store ALL pages"""
        
        # Check if data already exists
        try:
            existing_count = self.collection.count()
            if existing_count > 0 and not force_reprocess:
                print(f"📊 Found {existing_count} existing chunks in database")
                response = input("Data already exists. Reprocess anyway? (y/n): ").lower().strip()
                if response != 'y':
                    print("✅ Using existing processed data")
                    return existing_count
        except:
            pass
        
        print("Starting COMPLETE PDF processing pipeline...")
        print("This will take 30-90 minutes for 637 pages - please be patient!")
        
        # Extract text from ALL pages
        raw_text = self.extract_text_from_pdf(pdf_path)
        if not raw_text:
            print("No text extracted from PDF")
            return 0
        
        print(f"Extracted {len(raw_text):,} characters from PDF")
        
        # Clean text
        clean_text = self.clean_text(raw_text)
        
        # Create chunks
        chunks = self.chunk_text(clean_text)
        
        if not chunks:
            print("No chunks created")
            return 0
        
        # Clear existing data if reprocessing
        if force_reprocess or existing_count > 0:
            try:
                self.chroma_client.delete_collection("medical_textbook")
                self.collection = self.chroma_client.create_collection("medical_textbook")
                print("Cleared old data, starting fresh")
            except:
                pass
        
        # Prepare data for vector storage
        documents = [chunk['text'] for chunk in chunks]
        metadatas = [
            {
                'page': chunk['page'], 
                'chunk_id': chunk['chunk_id'],
                'word_count': chunk['word_count']
            } 
            for chunk in chunks
        ]
        ids = [f"chunk_{chunk['chunk_id']}" for chunk in chunks]
        
        print(f"Generating embeddings for {len(chunks)} chunks...")
        print("   This is the slowest step - creating AI embeddings for search...")
        
        try:
            # Process in batches to show progress and handle memory
            batch_size = 50  # Smaller batches for stability
            total_batches = (len(chunks) + batch_size - 1) // batch_size
            
            for batch_idx in range(0, len(chunks), batch_size):
                batch_end = min(batch_idx + batch_size, len(chunks))
                current_batch = batch_idx // batch_size + 1
                
                progress = (current_batch / total_batches) * 100
                print(f"   Processing batch {current_batch}/{total_batches} ({progress:.1f}%) - chunks {batch_idx + 1}-{batch_end}")
                
                batch_docs = documents[batch_idx:batch_end]
                batch_meta = metadatas[batch_idx:batch_end]
                batch_ids = ids[batch_idx:batch_end]
                
                # Generate embeddings for this batch
                embeddings = self.embedding_model.encode(batch_docs, show_progress_bar=False)
                
                # Store in database
                self.collection.add(
                    embeddings=embeddings.tolist(),
                    documents=batch_docs,
                    metadatas=batch_meta,
                    ids=batch_ids
                )
            
            print("All embeddings stored in permanent database!")
            print("Successfully processed COMPLETE PDF!")
            print(f"Final stats: {len(chunks)} chunks from {len(set(chunk['page'] for chunk in chunks))} pages")
            
            # Verify storage
            final_count = self.collection.count()
            print(f"Verification: {final_count} chunks permanently stored")
            
            return len(chunks)
            
        except Exception as e:
            print(f"Error during processing: {e}")
            import traceback
            traceback.print_exc()
            return 0
    
    def get_statistics(self):
        """Get statistics about processed data"""
        try:
            count = self.collection.count()
            if count > 0:
                # Get sample data to analyze
                sample = self.collection.get(limit=min(100, count), include=['metadatas'])
                pages = set(meta['page'] for meta in sample['metadatas'])
                
                print("Database Statistics:")
                print(f"   Total chunks: {count}")
                print(f"   Pages covered: {len(pages)} (sample)")
                print(f"   Average words per chunk: {sum(meta.get('word_count', 0) for meta in sample['metadatas']) / len(sample['metadatas']):.1f}")
            else:
                print("No data in database yet")
        except Exception as e:
            print(f"Error getting statistics: {e}")

import os
import sys

# Force UTF-8 output so emojis render correctly on Windows terminals
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

from pdf_processor import PDFProcessor
from medical_chatbot import MedicalChatbot

def main():
    print("🏥 Medical Chatbot Setup")
    print("=" * 40)
    
    # Your PDF path
    pdf_path = r"C:\Users\dines\OneDrive\Desktop\MINI\project\Medical_book.pdf"
    
    # Check if PDF has been processed
    processor = PDFProcessor()
    chatbot = MedicalChatbot()
    
    # Check if PDF exists at startup
    if os.path.exists(pdf_path):
        print(f"✅ PDF found: {os.path.basename(pdf_path)}")
    else:
        print(f"❌ PDF not found at: {pdf_path}")
        print("Please ensure your Medical_book.pdf is in the correct location.")
    
    while True:
        print("\nOptions:")
        print("1. Process Medical Textbook PDF")
        print("2. Ask Medical Question")
        print("3. Exit")
        
        choice = input("\nSelect option (1-3): ").strip()
        
        if choice == "1":
            if os.path.exists(pdf_path):
                print(f"📖 Processing: {os.path.basename(pdf_path)}")
                print("⏳ This may take a few minutes depending on PDF size...")
                
                try:
                    chunk_count = processor.process_and_store_pdf(pdf_path)
                    print(f"✅ PDF processed successfully! {chunk_count} chunks stored.")
                    
                    # Reinitialize chatbot to connect to new data
                    chatbot = MedicalChatbot()
                    print("🤖 Chatbot ready for questions!")
                    
                except Exception as e:
                    print(f"❌ Error processing PDF: {e}")
                    print("Check if the PDF is readable and not corrupted.")
            else:
                print("❌ PDF file not found!")
                print(f"Expected location: {pdf_path}")
        
        elif choice == "2":
            question = input("\n🤔 Ask your medical question: ").strip()
            if question:
                print("🔍 Searching textbook...")
                result = chatbot.chat(question)
                
                print("\n" + "="*60)
                print("📋 ANSWER:")
                print(result['answer'])
                
                if result['sources']:
                    print(f"\n📖 Sources: {', '.join(result['sources'])}")
                
                print("="*60)
            else:
                print("❌ Please enter a question!")
        
        elif choice == "3":
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice! Please enter 1, 2, or 3.")

if __name__ == "__main__":
    main()

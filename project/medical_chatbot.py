import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
import requests
import json
from sentence_transformers import SentenceTransformer
import chromadb
from typing import Dict, List
import re


class MedicalChatbot:
    def __init__(self, model_name: str = "llama3.2:3b", collection_name: str = "medical_textbook"):
        # Avoid printing emojis on Windows consoles that default to a non-UTF8 codepage.
        print("Initializing Medical Chatbot...")
        self.model_name = model_name
        self.ollama_url = "http://localhost:11434/api/chat"
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Create persistent storage directory relative to this file,
        # so terminal cwd changes do not break database location.
        base_dir = os.path.dirname(os.path.abspath(__file__))
        storage_path = os.path.join(base_dir, "medical_chatbot_data")
        os.makedirs(storage_path, exist_ok=True)
        
        # Connect to persistent vector database
        self.chroma_client = chromadb.PersistentClient(path=storage_path)
        try:
            self.collection = self.chroma_client.get_collection(collection_name)
            chunk_count = self.collection.count()
            print(f"Connected to permanent textbook database ({chunk_count} chunks available)")
        except:
            print("No textbook data found. Please process your PDF first!")
            self.collection = None
    
    def test_ollama_connection(self) -> bool:
        """Test if Ollama is running and accessible"""
        try:
            test_data = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": False
            }
            response = requests.post(self.ollama_url, json=test_data, timeout=10)
            return response.status_code == 200
        except:
            return False
    
    def retrieve_context(self, question: str, top_k: int = 5) -> tuple:
        """Simplified search for relevant context"""
        if not self.collection:
            return "", [], []
        
        try:
            # Use similarity search only for simplicity
            similarity_results = self.collection.query(
                query_embeddings=self.embedding_model.encode([question]).tolist(),
                n_results=top_k,
                include=['documents', 'metadatas', 'distances']
            )
            
            if not similarity_results['documents'][0]:
                return "", [], []
            
            # Format context
            formatted_context = []
            metadatas = []
            
            for doc, meta in zip(similarity_results['documents'][0], similarity_results['metadatas'][0]):
                formatted_context.append(f"[Page {meta['page']}] {doc}")
                metadatas.append(meta)
            
            context = "\n\n".join(formatted_context)
            unique_pages = list(set(meta['page'] for meta in metadatas))
            unique_pages.sort()
            distances = similarity_results.get('distances', [[]])[0]
            
            return context, [{'page': page} for page in unique_pages], distances
            
        except Exception as e:
            print(f"Error in search: {e}")
            return "", [], []

    def _detect_question_intent(self, question: str) -> Dict:
        q = re.sub(r"\s+", " ", question.lower()).strip()
        m = re.search(r"symptoms?\s+of\s+([a-zA-Z\s\-]+)$", q)
        target = m.group(1).strip() if m else ""
        m_def = re.search(r"what\s+is\s+([a-zA-Z\s\-]+)\??$", q)
        def_target = m_def.group(1).strip() if m_def else ""
        m_cause = re.search(r"(what\s+causes|causes?\s+of)\s+([a-zA-Z\s\-]+)\??$", q)
        cause_target = m_cause.group(2).strip() if m_cause else ""
        generic_targets = {
            "headache", "headaches", "fever", "pain", "cough", "vomiting",
            "nausea", "dizziness", "fatigue", "weakness",
        }
        is_general_symptom = bool(target) and target in generic_targets
        is_definition = bool(def_target)
        is_causes = bool(cause_target)
        main_target = target or def_target or cause_target
        return {
            "is_general_symptom": is_general_symptom,
            "is_definition": is_definition,
            "is_causes": is_causes,
            "target": target,
            "main_target": main_target,
        }

    def _build_retrieval_query(self, question: str, intent: Dict) -> str:
        if intent.get("is_general_symptom") and intent.get("target"):
            target = intent["target"]
            return (
                f"general clinical symptoms and signs of {target} "
                f"without disease-specific causes"
            )
        if intent.get("is_definition") and intent.get("main_target"):
            t = intent["main_target"]
            return f"definition of {t} general description of {t}"
        if intent.get("is_causes") and intent.get("main_target"):
            t = intent["main_target"]
            return f"common causes of {t} general causes of {t}"
        return question

    def _sentence_fits_intent(self, sentence: str, intent: Dict) -> bool:
        s = sentence.lower()
        target = (intent.get("main_target") or "").lower()
        if target and target not in s:
            return False

        # For broad questions, avoid narrow disease framing unless explicitly requested.
        disease_markers = [
            "syndrome", "carcinoma", "adenovirus", "hiv", "oroya",
            "bronchitis", "migraine", "tumor", "cancer", "infection caused by",
        ]
        if (intent.get("is_definition") or intent.get("is_general_symptom") or intent.get("is_causes")):
            if target and target in {"fever", "headache", "cough", "pain"}:
                if any(dm in s for dm in disease_markers):
                    return False

        if intent.get("is_definition") and target:
            # Prefer definition-like sentence patterns.
            definition_markers = [f"{target} is", f"{target} refers to", f"{target} means", f"{target} is a"]
            if not any(m in s for m in definition_markers):
                return False

        if intent.get("is_causes"):
            cause_markers = ["cause", "caused by", "due to", "results from", "trigger"]
            if not any(m in s for m in cause_markers):
                return False

        if intent.get("is_general_symptom"):
            symptom_markers = ["symptom", "sign", "include", "includes", "characterized by"]
            if not any(m in s for m in symptom_markers):
                return False

        return True

    def _is_over_specific_for_broad_query(self, question: str, answer: str, intent: Dict) -> bool:
        if not (intent.get("is_definition") or intent.get("is_general_symptom") or intent.get("is_causes")):
            return False
        q = question.lower()
        a = answer.lower()
        disease_terms = [
            "migraine", "adenovirus", "oroya", "bartonellosis", "bronchitis",
            "hiv", "influenza", "carcinoma", "tumor", "syndrome",
        ]
        # If answer introduces disease terms not asked by user, treat as overspecific drift.
        for term in disease_terms:
            if term in a and term not in q:
                return True
        return False

    def _rerank_and_filter_context(
        self,
        question: str,
        docs: List[str],
        metas: List[Dict],
        distances: List[float],
        intent: Dict,
        keep_k: int = 3,
        distance_threshold: float = 1.05,
        min_score: float = 0.4,
        require_target_for_general: bool = True,
    ) -> tuple:
        keywords = self._keyword_terms(question)
        target = intent.get("target", "")
        pairs = []
        for i, doc in enumerate(docs):
            d = distances[i] if i < len(distances) else 9.0
            doc_lower = doc.lower()
            overlap = sum(1 for k in keywords if k in doc_lower)
            has_target = bool(target and target in doc_lower)
            score = overlap + (1.2 if has_target else 0.0) - (0.65 * d)
            pairs.append((score, doc, metas[i], d, has_target))

        pairs.sort(key=lambda x: x[0], reverse=True)

        # Stricter quality gates to avoid weak or drifting context.
        selected = []
        for score, doc, meta, dist, has_target in pairs:
            if dist > distance_threshold:
                continue
            if score < min_score:
                continue
            if require_target_for_general and intent.get("is_general_symptom") and target and (not has_target):
                continue
            selected.append((doc, meta, dist))
            if len(selected) >= keep_k:
                break

        if not selected:
            return "", [], []

        formatted = [f"[Page {m['page']}] {d}" for d, m, _ in selected]
        unique_pages = sorted(list({m["page"] for _, m, _ in selected}))
        selected_distances = [dist for _, _, dist in selected]
        return "\n\n".join(formatted), [{'page': p} for p in unique_pages], selected_distances

    def _keyword_terms(self, question: str) -> List[str]:
        words = re.findall(r"[a-zA-Z]{3,}", question.lower())
        stop = {
            "what", "which", "when", "where", "why", "how", "are", "the", "and",
            "for", "with", "from", "that", "this", "about", "can", "you", "your",
            "give", "tell", "explain", "symptoms",
        }
        return [w for w in words if w not in stop]

    def _extract_textbook_answer(self, question: str, context: str, max_sentences: int = 2) -> str:
        """
        Build a direct textbook extract by selecting the most relevant sentences
        from retrieved context (without model generation).
        """
        cleaned = re.sub(r"\[Page \d+\]\s*", "", context)
        raw_sentences = re.split(r"(?<=[.!?])\s+", cleaned)
        sentences = [s.strip() for s in raw_sentences if len(s.strip()) > 35]
        if not sentences:
            return ""

        keywords = self._keyword_terms(question)
        intent = self._detect_question_intent(question)
        scored = []
        for idx, sent in enumerate(sentences):
            s_lower = sent.lower()
            if not self._sentence_fits_intent(sent, intent):
                continue
            score = sum(1 for k in keywords if k in s_lower)
            # prefer more informative medium-length sentences
            if 60 <= len(sent) <= 260:
                score += 0.5
            target = (intent.get("main_target") or "").lower()
            if target and target in s_lower:
                score += 1.0
            if intent.get("is_definition") and (f"{target} is" in s_lower or f"{target} refers to" in s_lower):
                score += 1.5
            if intent.get("is_causes") and ("caused by" in s_lower or "cause" in s_lower):
                score += 1.0
            if intent.get("is_general_symptom") and ("include" in s_lower or "symptom" in s_lower):
                score += 1.0
            scored.append((score, -idx, sent))

        scored.sort(reverse=True)
        best = [item[2] for item in scored if item[0] > 0][:max_sentences]
        if not best:
            # If strict intent filter produced nothing, allow a softer fallback.
            for idx, sent in enumerate(sentences):
                s_lower = sent.lower()
                score = sum(1 for k in keywords if k in s_lower)
                scored.append((score, -idx, sent))
            scored.sort(reverse=True)
            best = [item[2] for item in scored[:1]]
        return " ".join(best)

    def _is_casual_message(self, text: str) -> bool:
        normalized = re.sub(r"[^a-zA-Z0-9\s]", "", text.lower()).strip()
        if not normalized:
            return True
        casual_patterns = [
            r"^(hi|hello|hey|hii|yo)$",
            r"^(good morning|good afternoon|good evening)$",
            r"^(how are you|how are u|whats up|what is up)$",
            r"^(thanks|thank you|ok|okay|cool|nice)$",
        ]
        return any(re.match(pattern, normalized) for pattern in casual_patterns)

    def _chat_casual(self, user_text: str) -> str:
        """Handle basic conversation through Ollama (non-textbook interaction)."""
        data = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a friendly medical study assistant. "
                        "For casual greetings or small talk, reply warmly in 1 sentence."
                    ),
                },
                {"role": "user", "content": user_text},
            ],
            "stream": False,
            "options": {
                "temperature": 0.4,
                "top_p": 0.9,
                "max_tokens": 60,
            },
        }
        try:
            response = requests.post(self.ollama_url, json=data, timeout=30)
            if response.status_code == 200:
                return response.json()["message"]["content"].strip()
            return "Hello! I am here to help with your medical textbook questions."
        except Exception:
            return "Hello! I am here to help with your medical textbook questions."

    def _chat_general_ollama(self, question: str) -> str:
        """Fallback answer directly from Ollama when textbook context is weak."""
        data = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a concise and safe medical assistant. "
                        "Give a short, clear answer in 1-2 sentences."
                    ),
                },
                {"role": "user", "content": question},
            ],
            "stream": False,
            "options": {
                "temperature": 0.2,
                "top_p": 0.9,
                "max_tokens": 120,
            },
        }
        try:
            response = requests.post(self.ollama_url, json=data, timeout=60)
            if response.status_code == 200:
                return response.json()["message"]["content"].strip()
            return "I am unable to generate an answer right now."
        except Exception:
            return "I am unable to generate an answer right now."

    def explain_report(self, report_text: str, user_request: str = "") -> str:
        """Explain a medical report in simple language using Ollama."""
        cleaned = (report_text or "").strip()
        if not cleaned:
            return "I could not read any text from the uploaded report."

        prompt = f"""You are a helpful medical assistant.
Explain the uploaded doctor report in simple, non-technical language.
Do not give a diagnosis. Do not claim certainty. Be careful and clear.

USER REQUEST:
{user_request or "Explain this report."}

REPORT TEXT:
{cleaned[:12000]}

INSTRUCTIONS:
- Use short sections:
  1) What this report says
  2) Important findings
  3) What to discuss with the doctor
- Keep it concise and easy to understand.
- End with: "This is for educational purposes. Please consult your doctor for medical advice."
"""
        data = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {
                "temperature": 0.2,
                "top_p": 0.9,
                "max_tokens": 350,
            },
        }
        try:
            response = requests.post(self.ollama_url, json=data, timeout=90)
            if response.status_code == 200:
                text = response.json()["message"]["content"].strip()
                if "educational purposes" not in text.lower():
                    text += "\n\nThis is for educational purposes. Please consult your doctor for medical advice."
                return text
            return "I could not generate an explanation right now. Please try again."
        except Exception:
            return "I could not generate an explanation right now. Please try again."

    def _is_context_reliable(self, distances: List[float]) -> bool:
        """
        Chroma distance is lower when similarity is higher.
        Keep answers only when at least one match is reasonably close.
        """
        if not distances:
            return False
        best_distance = min(distances)
        return best_distance <= 1.25
    
    def generate_response(self, question: str, context: str, textbook_extract: str) -> str:
        """Generate one concise grounded final answer via LLaMA"""
        
        # Check Ollama connection first
        if not self.test_ollama_connection():
            return "❌ Cannot connect to Ollama. Please ensure Ollama is running."
        
        # CONCISE PROMPT - This is the key change!
        intent = self._detect_question_intent(question)
        extra_rule = ""
        if intent.get("is_general_symptom"):
            extra_rule = (
                "- The user asked a general symptom question. "
                "Do not introduce specific disease names unless they are explicitly in the question.\n"
            )

        prompt = f"""You are a medical textbook QA assistant.
Write one final answer using only the textbook evidence below.
Do not add any new details.

TEXTBOOK CONTENT:
{context}

TEXTBOOK EXTRACT:
{textbook_extract}

QUESTION: {question}

INSTRUCTIONS:
- Output one concise paragraph (1-2 sentences).
- Keep meaning consistent with textbook extract.
- Prefer textbook extract facts if there is any mismatch.
{extra_rule}- Avoid assumptions and avoid over-specific diagnoses.
- If unsure, output exactly:
  "I could not find a reliable answer in the provided textbook context."

FINAL ANSWER:"""

        data = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {
                "temperature": 0.1,
                "top_p": 0.9,
                "max_tokens": 100  # Limit response length
            }
        }
        
        try:
            response = requests.post(self.ollama_url, json=data, timeout=60)
            
            if response.status_code == 200:
                return response.json()['message']['content'].strip()
            else:
                return f"❌ Error from Ollama: {response.status_code}"
                
        except requests.exceptions.Timeout:
            return "❌ Response timeout. Try a simpler question."
        except requests.exceptions.ConnectionError:
            return "❌ Cannot connect to Ollama. Please ensure Ollama is running."
        except Exception as e:
            return f"❌ Error generating response: {str(e)}"
    
    def chat(self, question: str) -> Dict:
        """Main chat function"""
        print(f"Searching textbook for: '{question}'")
        question = question.strip()
        if not question:
            return {"answer": "Please type a question.", "sources": []}

        if self._is_casual_message(question):
            return {
                "answer": self._chat_casual(question),
                "sources": []
            }
        
        # Retrieve relevant context
        intent = self._detect_question_intent(question)
        retrieval_query = self._build_retrieval_query(question, intent)
        raw_context, _, _ = self.retrieve_context(retrieval_query, top_k=7)
        if not raw_context:
            raw_context, _, _ = self.retrieve_context(question, top_k=7)

        # Run retrieval again in structured form for reranking/filtering.
        try:
            raw = self.collection.query(
                query_embeddings=self.embedding_model.encode([retrieval_query]).tolist(),
                n_results=7,
                include=['documents', 'metadatas', 'distances']
            )
            docs = raw.get('documents', [[]])[0]
            metas = raw.get('metadatas', [[]])[0]
            distances = raw.get('distances', [[]])[0]
        except Exception:
            docs, metas, distances = [], [], []

        # Pass 1: strict grounding
        context, sources, distances = self._rerank_and_filter_context(
            question,
            docs,
            metas,
            distances,
            intent,
            keep_k=3,
            distance_threshold=1.05,
            min_score=0.4,
            require_target_for_general=True,
        )

        # Pass 2 (fallback): broader but still controlled, using original question.
        if not context:
            try:
                raw2 = self.collection.query(
                    query_embeddings=self.embedding_model.encode([question]).tolist(),
                    n_results=10,
                    include=['documents', 'metadatas', 'distances']
                )
                docs2 = raw2.get('documents', [[]])[0]
                metas2 = raw2.get('metadatas', [[]])[0]
                distances2 = raw2.get('distances', [[]])[0]
            except Exception:
                docs2, metas2, distances2 = [], [], []

            context, sources, distances = self._rerank_and_filter_context(
                question,
                docs2,
                metas2,
                distances2,
                intent,
                keep_k=3,
                distance_threshold=1.22,
                min_score=0.15,
                require_target_for_general=False,
            )
        
        if (not context) or (not self._is_context_reliable(distances)):
            fallback = self._chat_general_ollama(question)
            if "educational purposes" not in fallback.lower():
                fallback = fallback.strip() + " This is for educational purposes. Consult a medical professional."
            return {"answer": fallback, "sources": []}

        textbook_extract = self._extract_textbook_answer(question, context)
        if not textbook_extract:
            fallback = self._chat_general_ollama(question)
            if "educational purposes" not in fallback.lower():
                fallback = fallback.strip() + " This is for educational purposes. Consult a medical professional."
            return {"answer": fallback, "sources": []}
        
        print(f"Found relevant content from {len(sources)} page(s)")
        
        # Generate response
        response = self.generate_response(question, context, textbook_extract)
        if not response:
            response = "I could not find a reliable answer in the provided textbook context."
        # Remove model-added meta notes so UI always shows one clean answer.
        response = re.sub(r"\n+\s*note:.*$", "", response, flags=re.IGNORECASE | re.DOTALL).strip()
        if self._is_over_specific_for_broad_query(question, response, intent):
            fallback = self._chat_general_ollama(question)
            if "educational purposes" not in fallback.lower():
                fallback = fallback.strip() + " This is for educational purposes. Consult a medical professional."
            return {"answer": fallback, "sources": []}
        if "educational purposes" not in response.lower():
            response = response.strip() + " This is for educational purposes. Consult a medical professional."
        
        return {
            "answer": response,
            "sources": [f"Page {source['page']}" for source in sources]
        }
    
    def get_random_topics(self, count: int = 5) -> List[str]:
        """Get random topics from the textbook for inspiration"""
        if not self.collection:
            return []
        
        try:
            # Get random sample of chunks
            sample_size = min(20, self.collection.count())
            results = self.collection.get(limit=sample_size, include=['documents'])
            
            # Extract potential topics (simple keyword extraction)
            topics = []
            common_medical_terms = ['diabetes', 'hypertension', 'cancer', 'heart', 'blood', 'infection', 'treatment', 'diagnosis', 'symptoms', 'disease']
            
            for doc in results['documents']:
                for term in common_medical_terms:
                    if term.lower() in doc.lower() and term not in topics:
                        topics.append(term.title())
                        if len(topics) >= count:
                            break
                if len(topics) >= count:
                    break
            
            return topics[:count]
        except:
            return []
    
    def search_by_page(self, page_number: int) -> Dict:
        """Search for content from a specific page"""
        if not self.collection:
            return {"content": "No data available", "chunks_found": 0}
        
        try:
            results = self.collection.get(
                where={"page": page_number},
                include=['documents', 'metadatas']
            )
            
            if results['documents']:
                content = "\n\n".join(results['documents'])
                return {
                    "content": content,
                    "chunks_found": len(results['documents']),
                    "page": page_number
                }
            else:
                return {
                    "content": f"No content found for page {page_number}",
                    "chunks_found": 0,
                    "page": page_number
                }
        except Exception as e:
            return {
                "content": f"Error searching page {page_number}: {e}",
                "chunks_found": 0,
                "page": page_number
            }
    
    def get_database_info(self) -> Dict:
        """Get information about the database"""
        if not self.collection:
            return {"status": "No database connected"}
        
        try:
            count = self.collection.count()
            if count > 0:
                # Get sample to analyze pages
                sample = self.collection.get(limit=min(100, count), include=['metadatas'])
                pages = set(meta['page'] for meta in sample['metadatas'])
                
                return {
                    "status": "Connected",
                    "total_chunks": count,
                    "sample_pages": len(pages),
                    "example_pages": sorted(list(pages))[:10]
                }
            else:
                return {"status": "Database empty"}
        except Exception as e:
            return {"status": f"Error: {e}"}

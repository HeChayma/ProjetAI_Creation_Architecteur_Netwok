import os
import shutil
import json
from typing import List, Dict, Optional


from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
# from langchain_community.retrievers.multi_query import MultiQueryRetriever # Removed due to environment issues

class NetworkRAG:
    def __init__(self, pdf_dir: str = "PDF_RAG", persist_dir: str = "./faiss_index", model_name: str = "gemma3:1b"):
        self.pdf_dir = pdf_dir
        self.persist_dir = persist_dir
        self.model_name = model_name
        self.embedding_function = OllamaEmbeddings(model="nomic-embed-text") # Using a better embedding model if available, otherwise fallback to gemma or generic
        
        # Initialize Vector Store (Lazy load)
        self.vector_store = None
        self._load_vector_store()

    def _load_vector_store(self):
        """Loads the FAISS index from disk if it exists."""
        if os.path.exists(os.path.join(self.persist_dir, "index.faiss")):
            try:
                self.vector_store = FAISS.load_local(
                    self.persist_dir, 
                    self.embedding_function,
                    allow_dangerous_deserialization=True
                )
                print(f"✅ FAISS index loaded from {self.persist_dir}")
            except Exception as e:
                print(f"Error loading FAISS index: {e}")
                self.vector_store = None

    def is_indexed(self) -> bool:
        """Checks if the index is currently loaded and ready."""
        return self.vector_store is not None

    def index_documents(self, status_callback=None) -> str:
        """
        Reads PDFs, chunks them, and creates embeddings in FAISS.
        """
        if not os.path.exists(self.pdf_dir):
            return f"❌ Directory {self.pdf_dir} not found."

        try:
            if status_callback: status_callback("📂 Recherche des fichiers PDF...")
            
            # Get list of PDF files recursively
            pdf_files = []
            for root, dirs, files in os.walk(self.pdf_dir):
                for file in files:
                    if file.lower().endswith('.pdf'):
                        pdf_files.append(os.path.join(root, file))

            if not pdf_files:
                return f"⚠️ Aucun fichier PDF trouvé dans {self.pdf_dir}"

            all_documents = []
            for i, pdf_path in enumerate(pdf_files):
                file_name = os.path.basename(pdf_path)
                if status_callback: status_callback(f"📄 [{i+1}/{len(pdf_files)}] Chargement de : {file_name}...")
                try:
                    loader = PyPDFLoader(pdf_path)
                    all_documents.extend(loader.load())
                except Exception as e:
                    print(f"Erreur chargement {file_name}: {e}")

            if not all_documents:
                return "⚠️ Aucun contenu extrait des PDFs."

            if status_callback: status_callback(f"✂️ Découpage technique de {len(all_documents)} pages...")
            
            # Splitter
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            splits = text_splitter.split_documents(all_documents)

            if status_callback: status_callback(f"💾 Vectorisation de {len(splits)} segments avec FAISS & Ollama (nomic-embed-text)...")
            
            # Create/Reset Vector Store
            if os.path.exists(self.persist_dir):
                 try:
                    shutil.rmtree(self.persist_dir)
                 except Exception as e:
                    if status_callback: status_callback(f"⚠️ Note: Impossible de supprimer l'ancien index: {e}")

            self.vector_store = FAISS.from_documents(
                documents=splits,
                embedding=self.embedding_function
            )
            self.vector_store.save_local(self.persist_dir)
            
            return f"✅ Indexation terminée! {len(splits)} segments créés."
            
        except Exception as e:
            return f"❌ Erreur critique lors de l'indexation: {str(e)}"

    def get_component_config(self, component_type: str, component_label: str, context_context: str = "") -> str:
        """
        Generates a configuration for a specific component using RAG.
        """
        if not self.vector_store:
            return "⚠️ Base de connaissances non disponible. Veuillez l'indexer."

        # Prompt for Configuration
        # Prompt for Configuration - Expert CCIE approach
        template = """Tu es un Expert Architecte Réseau (CCIE). 
        Ta mission : Fournir une CONFIGURATION CLI PRÉCISE et SÉCURISÉE.
        
        DOCS (Contexte):
        {context}
        
        DEMANDE:
        Équipement: {component_type} (Label: {component_label})
        Projet: {project_context}
        
        RÈGLES:
        1. Utilise les commandes des DOCS en priorité.
        2. Si les DOCS sont pauvres, utilise tes connaissances d'expert pour donner une configuration standard (Cisco/Fortinet).
        3. Sois technique : Donne UNIQUEMENT les blocs de code CLI et de brèves explications.
        4. Format: Markdown.
        """
        
        prompt = ChatPromptTemplate.from_template(template)
        llm = ChatOllama(model=self.model_name, temperature=0.1)
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 5})
        
        # 1. Simple Direct Retrieval
        query = f"Configuration technique CLI pour {component_type} {component_label}"
        try:
            context_docs = retriever.invoke(query)
            
            # Simple chain definition
            chain = prompt | llm | StrOutputParser()
            
            response = chain.invoke({
                "context": context_docs,
                "component_type": component_type,
                "component_label": component_label,
                "project_context": context_context
            })
            return response
        except Exception as e:
            return f"⚠️ Erreur de génération configuration: {str(e)}"

    def get_architectural_best_practices(self, user_need: str) -> str:
        """
        Retrieves architectural patterns and best practices related to the user's need.
        """
        if not self.vector_store:
            return ""
            
        query = f"Modèles d'architecture réseau, topologies et bonnes pratiques pour : {user_need}"
        try:
            docs = self.vector_store.as_retriever(search_kwargs={"k": 2}).invoke(query)
            # On limite la taille de chaque extrait pour ne pas saturer le prompt
            context = "\n---\n".join([d.page_content[:500] + "..." for d in docs])
            return context
        except:
            return ""

    def explain_architecture(self, architecture_data: Dict) -> str:
        """
        Provides a global technical explanation of the architecture using RAG.
        """
        if not self.vector_store:
            return "⚠️ Base de connaissances non disponible."

        query = f"Explique l'architecture réseau suivante: {json.dumps(architecture_data)}"
        
        # Simple RAG chain for explanation
        template = """Tu es un architecte réseau senior.
        Basé sur la documentation technique suivante, explique les choix de conception et le fonctionnement de l'architecture proposée par l'utilisateur.
        
        DOCUMENTATION:
        {context}
        
        ARCHITECTURE:
        {architecture}
        
        RÈGLES :
        1. Explique comment les Switchs regroupent les équipements d'une même zone.
        2. Justifie le rôle du Firewall et du Router comme passerelles entre zones.
        3. Mentionne les protocoles probables (BGP, OSPF, VLANs, etc.) si mentionnés dans le contexte.
        4. Sois pédagogique mais technique.
        
        EXPLICATION:
        """
        
        prompt = ChatPromptTemplate.from_template(template)
        llm = ChatOllama(model=self.model_name, temperature=0.3)
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 5})

        try:
            context_docs = retriever.invoke(json.dumps(architecture_data))
            
            # Simple manual formatting to avoid dictionary errors in prompt
            prompt_input = prompt.format(
                context=context_docs, 
                architecture=json.dumps(architecture_data)
            )
            response = llm.invoke(prompt_input)
            return response.content
        except Exception as e:
            return f"⚠️ Erreur d'explication: {str(e)}"

if __name__ == "__main__":
    # Test simple
    import json
    rag = NetworkRAG()
    # rag.index_documents() # Uncomment to test indexing
    # print(rag.get_component_config("Router", "Core-Router", "Unified campus network"))

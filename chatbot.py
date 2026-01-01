import streamlit as st
import ollama
from diagrams import Diagram, Cluster
import json
import re
import os
import tempfile
import time
from rag_engine import NetworkRAG

# Configuration de la page
st.set_page_config(
    page_title="Générateur d'Architecture Réseau IA",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé
st.markdown("""
<style>
    .main-header { font-size: 2.5rem; color: #1E3A8A; text-align: center; margin-bottom: 1rem; }
    .stButton > button { width: 100%; background-color: #3B82F6; color: white; font-weight: bold; }
    .chat-card { 
        padding: 1.5rem; 
        border-radius: 10px; 
        border: 1px solid #E2E8F0; 
        background-color: #F8FAFC;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Titre principal
st.markdown('<h1 class="main-header">🌐 Architecte Réseau IA</h1>', unsafe_allow_html=True)

# Sidebar pour la configuration
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    selected_model = "gemma3:1b"
    
    st.markdown("---")
    project_name = st.text_input("Nom du projet", "Mon Projet Réseau")
    user_count = st.number_input("Nombre d'utilisateurs", 1, 10000, 5)

    st.markdown("---")
    st.markdown("### 🔧 Paramètres IA")
    temperature = st.slider("Température", 0.0, 1.0, 0.1, 0.1)
    max_tokens = st.slider("Max tokens (Vitesse/Taille)", 256, 4096, 1024, 128)

    st.markdown("---")
    st.markdown("### 📚 RAG (Documents PDF)")
    if 'rag' not in st.session_state:
        st.session_state.rag = NetworkRAG()
    
    indexed = st.session_state.rag.is_indexed()
    if indexed:
        st.success("✅ Documents indexés (Prêt)")
        btn_label = "🔄 Re-indexer les documents"
    else:
        st.warning("⚠️ Aucun index trouvé")
        btn_label = "🚀 Indexer les documents"

    if st.button(btn_label):
        status_container = st.empty()
        def update_status(msg):
            status_container.info(msg)
        
        with st.spinner("Indexation en cours..."):
            result = st.session_state.rag.index_documents(status_callback=update_status)
            status_container.success(result)
            st.rerun()

# Classe pour créer des composants réseau
class NetworkComponent:
    @staticmethod
    def create_component(comp_type, label):
        from diagrams.onprem.compute import Server
        from diagrams.onprem.network import Internet, Haproxy
        from diagrams.onprem.database import PostgreSQL
        from diagrams.onprem.client import User, Client
        from diagrams.generic.network import Router, Switch, Firewall, VPN
        from diagrams.generic.device import Mobile, Tablet
        from diagrams.generic.storage import Storage
        from diagrams.programming.flowchart import Database
        
        t = comp_type.lower()
        if 'router' in t: return Router(label)
        if 'switch' in t: return Switch(label)
        if 'firewall' in t: return Firewall(label)
        if 'vpn' in t: return VPN(label)
        if 'loadbalancer' in t or 'lb' in t: return Haproxy(label)
        if 'database' in t or 'db' in t: return PostgreSQL(label)
        if 'storage' in t: return Storage(label)
        if 'server' in t: return Server(label)
        if 'user' in t or 'users' in t: return User(label)
        if 'workstation' in t or 'pc' in t: return Client(label)
        if 'mobile' in t or 'phone' in t: return Mobile(label)
        if 'tablet' in t: return Tablet(label)
        if 'internet' in t or 'wan' in t: return Internet(label)
        if 'wifi' in t: return Internet("WiFi")
        return Server(label)

def analyze_network_specs(specs_text, rag_context=""):
    schema = {
        "architecture_name": "Nom",
        "description": "Description",
        "zones": ["Zone1", "Zone2"],
        "components": [{"name": "id", "type": "type", "label": "label", "zone": "zone"}],
        "connections": [{"from": "id1", "to": "id2"}]
    }
    
    context_str = f"\nGUIDELINES (issus de la documentation) :\n{rag_context}\n" if rag_context else ""

    prompt = f"""
    Expert Architecte CCIE. Ta mission est de générer le JSON d'architecture en te basant sur le besoin et les GUIDELINES documentaires.
    {context_str}
    
    RÈGLES CRITIQUES :
    1. TOPOLOGIE : PC/Serveurs -> Switch -> Firewall -> Router -> WAN.
    2. ZONES : "WAN", "DMZ" (serveurs publics), "LAN" (utilisateurs), "DATABASE".
    3. SWITCH : Obligatoire pour connecter les équipements d'une même zone.
    
    BESOIN : {specs_text}
    
    Format JSON strict : {json.dumps(schema)}
    Répond UNIQUEMENT en JSON.
    """
    
    try:
        response = ollama.chat(
            model=selected_model,
            messages=[
                {'role': 'system', 'content': 'Tu es un générateur de JSON technique. Ne parle pas, donne uniquement le code JSON.'},
                {'role': 'user', 'content': prompt}
            ],
            options={'temperature': 0.1, 'num_predict': max_tokens}
        )
        content = response['message']['content'].strip()
        
        # Recherche optimisée du JSON (greedy but safe)
        json_match = re.search(r'(\{.*\})', content, re.DOTALL)
        if json_match:
            try:
                # Éviter de parser des blocs trop gros si possible, ou valider rapidement
                candidate = json_match.group(1)
                if len(candidate) > 10000: # Sécurité pour éviter de freezer Python
                     st.warning("Réponse IA trop volumineuse, tentative de nettoyage...")
                     candidate = candidate[:10000].rsplit('}', 1)[0] + '}'
                
                return json.loads(candidate)
            except json.JSONDecodeError:
                # Fallback : recherche de blocs individuels plus petits
                matches = re.finditer(r'\{[^{}]*\}', content)
                for match in reversed(list(matches)):
                    try:
                        data = json.loads(match.group())
                        if "components" in data: return data
                    except: continue
                
                # Debug info
                st.error("Impossible de décoder le JSON.")
                with st.expander("Debug - Réponse brute"):
                    st.code(content)
        else:
            st.error("Aucun JSON détecté.")
            with st.expander("Debug - Réponse brute"):
                st.code(content)
        
        return None
    except Exception as e:
        st.error(f"Erreur système IA : {str(e)}")
        return None

def generate_network_diagram(architecture_data):
    try:
        tmp_dir = tempfile.mkdtemp()
        filename = os.path.join(tmp_dir, "diagram")
        
        # Configuration visuelle pour une meilleure occupation de l'espace
        graph_attr = {
            "fontsize": "20",
            "ranksep": "2.0",  # Augmentation pour étaler horizontalement
            "nodesep": "0.8",  # Espace entre les icônes
            "pad": "0.2",
            "splines": "ortho" # Lignes droites et professionnelles
        }
        node_attr = {
            "width": "0.6",
            "height": "0.6",
            "fontsize": "10"
        }

        with Diagram(architecture_data.get("architecture_name", "Architecture"),
                     show=False, filename=filename, direction="LR", outformat="png",
                     graph_attr=graph_attr, node_attr=node_attr):
            instances = {}
            zones_data = architecture_data.get("zones", ["Default"])
            components = architecture_data.get("components", [])
            comp_by_zone = {}
            for comp in components:
                z = comp.get("zone", "Default")
                comp_by_zone.setdefault(z, []).append(comp)

            # Ordre de création préféré pour forcer l'affichage de Gauche à Droite
            preferred_order = ["WAN", "Internet", "Firewall", "DMZ", "Gateway", "LAN", "Users", "Management", "Database", "Storage"]
            
            # Trier les zones existantes selon l'ordre préféré
            existing_zones = list(comp_by_zone.keys())
            sorted_zones = sorted(existing_zones, key=lambda x: preferred_order.index(x) if x in preferred_order else 99)

            # Création des Clusters dans l'ordre trié
            for zone_name in sorted_zones:
                zone_comps = comp_by_zone[zone_name]
                if zone_name != "Default":
                    with Cluster(zone_name):
                        for comp in zone_comps:
                            comp_name = comp.get("name")
                            instances[comp_name] = NetworkComponent.create_component(comp.get("type"), comp.get("label"))
                else:
                    # Composants par défaut (hors zones)
                    for comp in zone_comps:
                        comp_name = comp.get("name")
                        instances[comp_name] = NetworkComponent.create_component(comp.get("type"), comp.get("label"))

            for conn in architecture_data.get("connections", []):
                src, dst = conn.get("from"), conn.get("to")
                if src in instances and dst in instances:
                    instances[src] >> instances[dst]

        with open(filename + ".png", "rb") as f:
            image_bytes = f.read()
        os.unlink(filename + ".png")
        os.rmdir(tmp_dir)
        return image_bytes
    except Exception as e:
        st.error(f"Erreur diagramme : {str(e)}")
        return None

# Session State for Chat
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display conversion history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        if "architecture" in message:
            arch = message["architecture"]
            st.markdown(f"**{arch['architecture_name']}**")
            st.info(arch['description'])
            
            if "diagram_bytes" in message:
                st.image(message["diagram_bytes"], width="stretch")
            
            # Affichage automatique de l'explication technique
            if "explanation" in message:
                with st.expander("🔍 Analyse Technique de l'Architecte", expanded=True):
                    st.markdown(message["explanation"])
            
            # Affichage automatique des configurations
            if "configurations" in message:
                with st.expander("📄 Scripts de Configuration CLI", expanded=False):
                    for comp_name, config_text in message["configurations"].items():
                        st.markdown(f"### {comp_name}")
                        st.markdown(config_text)
                        st.markdown("---")

# User Input
if prompt := st.chat_input("Ex: J'ai besoin d'un site e-commerce avec 3 serveurs web et une DB isolée..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.rerun()

# Processing Logic (Outside input to handle rerun properly if needed, but here simple flow)
if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    user_msg = st.session_state.messages[-1]
    with st.chat_message("assistant"):
        status_bar = st.empty()
        start_time = time.time()
        
        with st.spinner("Analyse documentaire et conception..."):
            full_specs = f"PROJET: {project_name}\nUTILISATEURS: {user_count}\nBESOIN: {user_msg['content']}"
            
            # Recherche RAG amont
            rag_context = ""
            if st.session_state.rag.is_indexed():
                status_bar.info("Initialisation : Recherche dans les PDF...")
                rag_context = st.session_state.rag.get_architectural_best_practices(user_msg['content'])
            
            status_bar.info(f"Étape 1/3 : Conception de l'architecture ({int(time.time() - start_time)}s)")
            architecture = analyze_network_specs(full_specs, rag_context)
            
            if architecture:
                status_bar.info(f"Étape 2/3 : Génération du diagramme ({int(time.time() - start_time)}s)")
                # 1. Diagramme
                diagram_bytes = generate_network_diagram(architecture)
                
                # 2. Explication automatique (si RAG prêt)
                explanation = "Documentation non indexée."
                if st.session_state.rag.is_indexed():
                    status_bar.info(f"Étape 3/3 : Audit technique et audit de sécurité ({int(time.time() - start_time)}s)")
                    explanation = st.session_state.rag.explain_architecture(architecture)
                
                # 3. Configurations automatiques pour les équipements clés
                configs = {}
                if st.session_state.rag.is_indexed():
                    # On ne met pas à jour le status_bar ici pour ne pas saturer l'UI, 
                    # mais on peut le faire une fois par composant si besoin.
                    for comp in architecture.get('components', []):
                        c_type = comp.get('type', '').lower()
                        c_label = comp.get('label', '')
                        keywords = ['firewall', 'router', 'switch', 'vpn', 'lb', 'loadbalancer', 'proxy', 'server', 'db', 'database']
                        if any(k in c_type for k in keywords):
                            status_bar.info(f"💾 Génération config : {c_label} ({int(time.time() - start_time)}s)")
                            cfg = st.session_state.rag.get_component_config(
                                comp.get('type'), c_label, full_specs
                            )
                            if cfg and "⚠️" not in cfg:
                                configs[c_label] = cfg
                
                status_bar.empty() # Nettoyage final
                response_content = f"J'ai conçu votre architecture réseau en **{int(time.time() - start_time)} secondes**."
                
                # Add assistant response to history
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": response_content,
                    "architecture": architecture,
                    "diagram_bytes": diagram_bytes,
                    "explanation": explanation,
                    "configurations": configs,
                    "original_specs": full_specs
                })
            else:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "⚠️ Désolé, je n'ai pas pu concevoir l'architecture à partir de ces spécifications. Veuillez réessayer avec plus de détails."
                })
            st.rerun()

# 📄 RAG PDF Chatbot — Assistant IA Local

Un chatbot conversationnel qui vous permet d'**interroger n'importe quel document PDF** en langage naturel, entièrement en local. Basé sur l'architecture **RAG (Retrieval-Augmented Generation)**, il combine la recherche sémantique vectorielle avec un LLM local via Ollama pour fournir des réponses précises et contextualisées, avec mémoire conversationnelle.

---

## 🧰 Prérequis

- **Python** 3.10+
- **Ollama** installé et en cours d'exécution

---

## 📦 Étape 1 — Installer Ollama et le modèle

### Installer Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

> Pour Windows/macOS : téléchargez l'installeur sur [https://ollama.com/download](https://ollama.com/download)

### Télécharger le modèle LLM

```bash
ollama pull llama3.2
```

### Vérifier qu'Ollama tourne

```bash
ollama serve
```

> Ollama doit rester actif en arrière-plan pendant l'utilisation de l'application.

---

## 🐍 Étape 2 — Créer l'environnement virtuel

```bash
# Créer l'environnement
python3 -m venv rag-venv

# Activer l'environnement
# Sur Linux / macOS :
source rag-venv/bin/activate

# Sur Windows :
rag-venv\Scripts\activate
```

> Votre terminal doit afficher `(rag-venv)` au début de la ligne pour confirmer l'activation.

---

## 📋 Étape 3 — Fichier des dépendances

Créez un fichier `requirements.txt` à la racine du projet avec le contenu suivant :

```
langchain-community
langchain-text-splitters
langchain-ollama
langchain-core
chromadb
pypdf
```

---

## ⬇️ Étape 4 — Installer les dépendances

```bash
pip install -r requirements.txt
```

---

## 📁 Étape 5 — Préparer votre document

Placez votre fichier PDF à la racine du projet, puis mettez à jour la variable `pdf_path` dans `app.py` :

```python
pdf_path = "votre_document.pdf"  # Remplacez par le nom de votre fichier
```

---

## 🚀 Étape 6 — Lancer l'application

```bash
python3 app.py
```

Vous verrez :

```
Indexation du document en cours...

--- IA prête ! Posez vos questions sur le document (tapez 'quit' pour sortir) ---

Votre question :
```

Posez vos questions librement. Tapez `quit` pour quitter.

---

## 🗂️ Structure du projet

```
.
├── app.py               # Script principal
├── requirements.txt     # Dépendances Python
├── votre_document.pdf   # Votre fichier PDF source
└── README.md            # Ce fichier
```

---

## ⚙️ Fonctionnement

```
PDF → Découpage en chunks → Embeddings vectoriels → ChromaDB
                                                          ↓
Question utilisateur → Reformulation contextuelle → Recherche sémantique
                                                          ↓
                                          Contexte + Historique → LLM → Réponse
```

| Composant | Rôle |
|---|---|
| `PyPDFLoader` | Lecture et extraction du texte PDF |
| `RecursiveCharacterTextSplitter` | Découpage en morceaux de 800 caractères |
| `OllamaEmbeddings` | Conversion du texte en vecteurs numériques |
| `ChromaDB` | Stockage et recherche vectorielle |
| `ChatOllama` | Modèle LLM local (llama3.2) |
| `MessagesPlaceholder` | Gestion de la mémoire conversationnelle |

---

## 💡 Conseils d'utilisation

- **Questions précises** → meilleures réponses
- **Questions avec pronoms** (`il`, `ses`, `ces`) → fonctionne grâce à la mémoire contextuelle
- **Changer de modèle** → remplacez `llama3.2` par `mistral`, `gemma3`, etc. dans `app.py`
- **Changer de PDF** → modifiez uniquement la variable `pdf_path`

---

## 🛠️ Dépannage

| Erreur | Solution |
|---|---|
| `Connection refused` | Lancez `ollama serve` dans un autre terminal |
| `Model not found` | Exécutez `ollama pull llama3.2` |
| `No module named '...'` | Vérifiez que le venv est activé et relancez `pip install -r requirements.txt` |
| Réponses hors-sujet | Vérifiez que `pdf_path` pointe vers le bon fichier |

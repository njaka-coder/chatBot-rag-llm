import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

# 1. Charger le document
pdf_path = "cv.pdf"
loader = PyPDFLoader(pdf_path)
docs = loader.load()

# 2. Découper le texte
text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
splits = text_splitter.split_documents(docs)

# 3. Embeddings et base vectorielle
print("Indexation du document en cours...")
embeddings = OllamaEmbeddings(model="llama3.2")
vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# 4. Modèle
llm = ChatOllama(model="llama3.2", temperature=0)

# 5. Prompt avec historique
prompt = ChatPromptTemplate.from_messages([
    ("system", """Tu es un assistant qui répond aux questions sur un document CV.
    Utilise UNIQUEMENT le contexte fourni pour répondre.
    Si la question utilise des pronoms comme 'il', 'elle', 'ses', 'ces', 
    réfère-toi à l'historique de conversation pour comprendre de qui on parle.
    Si tu ne trouves pas la réponse, dis-le clairement.

    Contexte du document :
    {context}"""),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
])

# 6. Fonction pour reformuler la question avec l'historique

def get_context_aware_query(query, chat_history):
    """Reformule la question en tenant compte de l'historique"""
    if not chat_history:
        return query
    
    # Crée un résumé de l'historique pour enrichir la requête de recherche
    history_text = "\n".join([
        f"Q: {m.content}" if isinstance(m, HumanMessage) else f"R: {m.content[:100]}..."
        for m in chat_history[-4:]  # 2 derniers échanges
    ])
    
    # Demande au LLM de reformuler
    reformulation_prompt = f"""Historique: {history_text}
    
Nouvelle question: {query}

Reformule la nouvelle question de façon autonome et complète en une phrase, 
en remplaçant les pronoms par les entités auxquelles ils font référence.
Réponds UNIQUEMENT avec la question reformulée, rien d'autre."""
    
    reformulated = llm.invoke(reformulation_prompt)
    return reformulated.content

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# 7. Interface de chat avec mémoire
print("\n--- IA prête ! Posez vos questions sur le document (tapez 'quit' pour sortir) ---")
chat_history = []

while True:
    query = input("\nVotre question : ")
    if query.lower() == 'quit':
        break

    # Reformuler la question avec le contexte de l'historique
    smart_query = get_context_aware_query(query, chat_history)
    print(f"  [Recherche sur : {smart_query}]")  # Debug, supprimable

    # Récupérer les documents pertinents
    context_docs = retriever.invoke(smart_query)
    context = format_docs(context_docs)

    # Générer la réponse
    chain = prompt | llm | StrOutputParser()
    response = chain.invoke({
        "context": context,
        "question": query,
        "chat_history": chat_history
    })

    # Mettre à jour l'historique
    chat_history.append(HumanMessage(content=query))
    chat_history.append(AIMessage(content=response))

    # Garder seulement les 10 derniers messages (5 échanges)
    if len(chat_history) > 10:
        chat_history = chat_history[-10:]

    print(f"\nRéponse : {response}")
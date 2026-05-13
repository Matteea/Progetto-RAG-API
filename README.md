# Advanced RAG con API Multi-Provider + Streamlit

Un sistema di **Retrieval-Augmented Generation (RAG) avanzato** con architettura modulare che supporta **tre provider LLM intercambiabili** (Ollama/Phi-3 in locale, OpenAI GPT-4o-mini, Anthropic Claude) tramite API key. Dotato di **chat con cronologia**, **citazione delle fonti** e struttura a moduli separati per massima manutenibilità.

> Vuoi la versione semplificata monofilo con Phi-3 completamente in locale? Guarda [Progetto-RAG-Ollama](https://github.com/Matteea/Progetto-RAG-Ollama).

---

## Indice

- [Differenze rispetto alla versione base](#-differenze-rispetto-alla-versione-base)
- [Cos'è il RAG con API? (Teoria)](#-cosè-il-rag-con-api-teoria)
- [Architettura del Progetto](#️-architettura-del-progetto)
- [Stack Tecnologico](#-stack-tecnologico)
- [Struttura dei File](#-struttura-dei-file)
- [Prerequisiti](#-prerequisiti)
- [Installazione](#-installazione)
- [Configurazione delle API Key](#-configurazione-delle-api-key)
- [Utilizzo](#-utilizzo)
- [Come Funziona (Passo per Passo)](#-come-funziona-passo-per-passo)
- [Spiegazione dei Moduli](#-spiegazione-dei-moduli)
- [Confronto tra i Modelli Supportati](#-confronto-tra-i-modelli-supportati)
- [Limitazioni e Possibili Miglioramenti](#-limitazioni-e-possibili-miglioramenti)

---

## Differenze rispetto alla versione base

| Feature | RAG-Ollama (base) | RAG-API (questo progetto) |
|---|---|---|
| **Provider LLM** | Solo Phi-3 locale | Phi-3, GPT-4o-mini, Claude |
| **API esterne** | No (100% offline) | Sì (OpenAI, Anthropic) |
| **Struttura codice** | File singolo (`main.py`) | Moduli separati nella cartella `rag/` |
| **Chat history** | No | Sì (`st.session_state`) |
| **Selezione modello** | Fissa | Selezionabile dalla sidebar |
| **Fonti delle risposte** | No | Sì (expander con chunk usati) |
| **Variabili d'ambiente** | No | `.env` con API key |
| **Chain LangChain** | `RetrievalQA` | `ConversationalRetrievalChain` |

---

## Cos'è il RAG con API? (Teoria)

### RAG Base vs RAG con API

Nel progetto precedente, tutto girava in locale con Ollama: nessun costo, nessuna connessione, ma limitato dalla potenza dell'hardware e dalla qualità del modello locale. Un RAG **con API esterne** consente di:

- Usare modelli di qualità superiore (GPT-4o, Claude 3.5 Sonnet...) senza scaricarli
- Switchare provider con un parametro, senza riscrivere la logica RAG
- Scalare a documenti più grandi grazie a context window più ampie

### Il Pattern Multi-Provider

La chiave di questo progetto è l'**astrazione del provider LLM**: la pipeline RAG non sa quale modello sta usando. Sa solo che riceve un oggetto `llm` compatibile con l'interfaccia LangChain, che sia Ollama, OpenAI o Anthropic.

```
┌───────────────────────────────────────────────┐
│               Pipeline RAG                    │
│  Loader → Splitter → Embeddings → ChromaDB    │
│              ↓                                │
│         Retriever → Chain                     │
│              ↓                                │
│         llm.invoke(prompt)                    │
└───────────────┬───────────────────────────────┘
                │ stesso identico codice
       ┌────────┼────────┐
       ▼        ▼        ▼
   Ollama   OpenAI   Anthropic
   (phi3)  (gpt-4o) (claude)
```

### Conversational Retrieval vs RetrievalQA

Rispetto alla versione base che usava `RetrievalQA` (ogni domanda è indipendente), questo progetto implementa una chain conversazionale che:

1. **Riformula la domanda** tenendo conto della cronologia della chat (es. "e lui?" → "e il personaggio X citato prima?")
2. **Recupera i chunk** rilevanti per la domanda riformulata
3. **Genera la risposta** con contesto sia del documento che della conversazione
4. **Ritorna le fonti** (i chunk effettivamente usati per rispondere)

```
Domanda attuale + Cronologia chat
          ↓
    [Riformulazione]   ← LLM step 1
          ↓
    [Ricerca Vettoriale]
          ↓
    [Risposta finale]  ← LLM step 2 (con contesto)
          ↓
    answer + source_documents
```

### Sicurezza: Variabili d'Ambiente

Le API key non vanno mai scritte nel codice. Questo progetto usa `python-dotenv` per caricarle da un file `.env` locale.

---

## Architettura del Progetto

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit UI                         │
│  ┌──────────────┐        ┌───────────────────────────┐  │
│  │   Sidebar    │        │       Chat Area           │  │
│  │ • Modello    │        │ • st.chat_message(user)   │  │
│  │   selector   │        │ • st.chat_message(asst.)  │  │
│  │              │        │ • Expander "Fonti usate"  │  │
│  └──────────────┘        └───────────────────────────┘  │
└────────────────────┬────────────────────────────────────┘
                     │  app.py
          ┌──────────▼──────────────────────────────┐
          │              rag/ package                │
          │                                         │
          │  config.py    → Costanti e configurazioni│
          │  loader.py    → Carica e splitta il PDF  │
          │  embeddings.py→ Modello di embedding     │
          │  vectorstore.py→ ChromaDB                │
          │  llm.py       → Selezione del provider   │
          │  chain.py     → Build della QA chain     │
          └──────────┬──────────────────────────────┘
                     │
          ┌──────────▼──────────────────────────────┐
          │           Provider LLM scelto            │
          │                                         │
          │  Ollama (localhost)  →  phi3             │
          │  OpenAI API          →  gpt-4o-mini      │
          │  Anthropic API       →  claude           │
          └─────────────────────────────────────────┘
```

---

## Stack Tecnologico

| Componente | Tecnologia | Ruolo |
|---|---|---|
| **UI** | [Streamlit](https://streamlit.io/) | Interfaccia chat web |
| **Framework AI** | [LangChain](https://www.langchain.com/) | Orchestrazione RAG |
| **LLM Locale** | Phi-3 via [Ollama](https://ollama.com/) | Esecuzione offline |
| **LLM Cloud** | [OpenAI](https://openai.com/) GPT-4o-mini | API esterna |
| **LLM Cloud** | [Anthropic](https://www.anthropic.com/) Claude | API esterna |
| **Embedding** | OpenAI / Ollama Embeddings | Vettorizzazione testo |
| **Vector Store** | [ChromaDB](https://www.trychroma.com/) | Database vettoriale |
| **PDF Parser** | PyPDF | Estrazione testo da PDF |
| **Env Management** | python-dotenv | Gestione variabili d'ambiente |
| **Graph/Chain** | LangGraph | Orchestrazione avanzata |

---

## Struttura dei File

```
Progetto-RAG-API/
│
├── app.py                  # Entry point Streamlit
├── .env                    # API key
├── requirements.txt        # Dipendenze Python
│
└── rag/                    # Package modulare RAG
    ├── __init__.py
    ├── config.py           # Costanti (UPLOAD_DIR, chunk size...)
    ├── loader.py           # PyPDFLoader + TextSplitter
    ├── embeddings.py       # Modello di embedding
    ├── vectorstore.py      # Creazione ChromaDB
    ├── llm.py              # Factory per la scelta del modello
    └── chain.py            # Build della ConversationalRetrievalChain
```

### Perché la struttura modulare?

Rispetto a un singolo `main.py`, separare la logica in moduli porta vantaggi concreti:

- **Manutenibilità**: per cambiare vector store (da Chroma a FAISS) si modifica solo `vectorstore.py`
- **Testabilità**: ogni modulo può essere testato in isolamento
- **Leggibilità**: `app.py` è snello e descrive il flusso ad alto livello
- **Riusabilità**: il package `rag/` può essere importato in altri progetti

---

## Prerequisiti

- **Python** 3.9 o superiore
- **PyCharm** o qualsiasi IDE Python
- **Ollama** installato (solo se si usa il modello locale Phi-3)
- **API Key OpenAI** (solo se si usa GPT-4o-mini)
- **API Key Anthropic** (solo se si usa Claude)

---

## Installazione

### 1. Clona la Repository

```bash
git clone https://github.com/Matteea/Progetto-RAG-API.git
cd Progetto-RAG-API
```

### 2. Crea un Ambiente Virtuale

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Installa le Dipendenze

```bash
pip install -r requirements.txt
```

Le dipendenze principali includono `langchain`, `langchain-openai`, `langchain-anthropic`, `langchain-community`, `langchain-chroma`, `chromadb`, `streamlit`, `pypdf`, `ollama`, `python-dotenv`, `openai`, `anthropic` e LangGraph.

---

## Configurazione delle API Key

### 1. Crea il file `.env`

Crea un file `.env` nella root del progetto (già presente nella repo come esempio):

```env
OPENAI_API_KEY=your_key_here
ANTHROPIC_API_KEY=your_key_here
```

### 2. Sostituisci i placeholder con le tue chiavi reali

- **OpenAI**: ottieni la key su [platform.openai.com/api-keys](https://platform.openai.com/api-keys)
- **Anthropic**: ottieni la key su [console.anthropic.com](https://console.anthropic.com)

### 3. Aggiungi `.env` al `.gitignore`

```bash
echo ".env" >> .gitignore
```

### Configurazione per Ollama (modello locale)

Se vuoi usare Phi-3 senza API key:

```powershell
# Installa Ollama da https://ollama.com/download
ollama pull phi3
ollama pull nomic-embed-text
# Assicurati che il server giri su http://localhost:11434
```

Non servono API key: Ollama funziona completamente offline.

---

## Utilizzo

### Avvia l'applicazione

```bash
streamlit run app.py
```

Il browser si aprirà su `http://localhost:8501`.

### Flusso d'uso

1. **Seleziona il modello** dalla sidebar (`phi3`, `gpt-4o-mini`, o `claude`)
2. **Carica un PDF** tramite il file uploader
3. Attendi il messaggio *"Documento pronto!"*
4. **Chatta con il documento** usando il campo di input in basso
5. Consulta le **fonti usate** espandendo il pannello sotto ogni risposta

---

## Come Funziona (Passo per Passo)

### Step 1 — Upload e salvataggio del PDF

Il file viene salvato nella directory configurata in `rag/config.py` (`UPLOAD_DIR`), a differenza della versione base che usava sempre `temp.pdf`. Questo evita conflitti in caso di upload multipli.

```python
pdf_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
```

### Step 2 — Caricamento e Chunking (`rag/loader.py`)

`load_and_split_pdf()` carica il PDF con `PyPDFLoader` e lo divide in chunk tramite `RecursiveCharacterTextSplitter`, con parametri configurabili in `config.py`.

### Step 3 — Embedding e Vector Store (`rag/embeddings.py`, `rag/vectorstore.py`)

`get_embeddings()` ritorna il modello di embedding appropriato. `create_vector_store()` indicizza i chunk in ChromaDB e restituisce il vector store pronto per la ricerca.

### Step 4 — Selezione del LLM (`rag/llm.py`)

`get_llm(model_choice)` è una factory function che, in base alla stringa passata (`"phi3"`, `"gpt-4o-mini"`, `"claude"`), istanzia il client corretto. È qui che risiede tutta la logica di switching tra provider.

```python
# Logica semplificata di get_llm()
def get_llm(model_choice):
    if model_choice == "phi3":
        return Ollama(model="phi3")
    elif model_choice == "gpt-4o-mini":
        return ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"))
    elif model_choice == "claude":
        return ChatAnthropic(model="claude-3-5-sonnet", api_key=os.getenv("ANTHROPIC_API_KEY"))
```

### Step 5 — Build della Chain (`rag/chain.py`)

`build_chain()` costruisce una `ConversationalRetrievalChain` che:
- Prende il retriever dal vector store
- Restituisce i documenti sorgente (`return_source_documents=True`)
- Gestisce la cronologia della conversazione in modo nativo

### Step 6 — Chat con cronologia (`app.py`)

La cronologia viene mantenuta in `st.session_state.chat_history`. Ogni coppia domanda/risposta viene aggiunta alla lista e passata alla chain alla prossima invocazione, permettendo domande di follow-up contestuali.

```python
result = qa_chain.invoke({"question": question})
answer = result["answer"]
sources = result["source_documents"]  # chunk usati per rispondere
```

---

## Spiegazione dei Moduli

### `rag/config.py`
Centralizza tutte le costanti del progetto: percorso della directory di upload, dimensione dei chunk, overlap, numero di risultati del retriever (`k`). Modificare i parametri RAG da qui senza toccare la logica.

### `rag/loader.py`
Responsabile di leggere il PDF e restituire una lista di chunk. Incapsula `PyPDFLoader` + `RecursiveCharacterTextSplitter`.

### `rag/embeddings.py`
Restituisce il modello di embedding da usare per vettorizzare i chunk. Può essere aggiornato per usare embedding diversi (OpenAI, HuggingFace, ecc.) senza toccare il resto.

### `rag/vectorstore.py`
Crea il ChromaDB a partire dai chunk e dagli embedding. Punto di intervento per aggiungere persistenza su disco o switchare a un altro vector store.

### `rag/llm.py`
Factory del provider LLM. È il cuore del multi-provider: aggiungere un nuovo modello significa aggiungere un `elif` qui.

### `rag/chain.py`
Assembla la chain finale con retriever e LLM. Gestisce la configurazione della `ConversationalRetrievalChain` e il ritorno delle sorgenti.

---

## Confronto tra i Modelli Supportati

| Modello | Provider | Costo | Privacy | Context Window | Qualità |
|---|---|---|---|---|---|
| **phi3** | Ollama (locale) | Gratuito | Totale (offline) | ~4K token | Buona per doc. semplici |
| **gpt-4o-mini** | OpenAI API | A consumo | Dati inviati a OpenAI | 128K token | Molto alta |
| **claude** | Anthropic API | A consumo | Dati inviati ad Anthropic | 200K token | Eccellente su testi lunghi |

> Scegli **phi3** per documenti privati o senza connessione. Scegli **gpt-4o-mini** o **claude** per risposte più accurate su documenti complessi o molto lunghi.

---

## Limitazioni e Possibili Miglioramenti

### Limitazioni Attuali

- **ChromaDB in-memory**: il vector store non persiste al riavvio dell'app; ogni caricamento del PDF rigenera gli embedding da zero.
- **File singolo per sessione**: non è possibile interrogare più PDF contemporaneamente.
- **Embedding fisso**: gli embedding usano sempre lo stesso modello, indipendentemente dal provider LLM scelto.
- **Nessuna gestione errori API**: se la key non è valida o il credito è esaurito, l'app genera un errore non gestito.
- **`.env` committato**: il file `.env` con valori placeholder è presente nella repository pubblica — assicurarsi di non sovrascriverlo con le chiavi reali prima di committare.

### Possibili Miglioramenti

- **Persistenza ChromaDB**: aggiungere `persist_directory` in `vectorstore.py` per salvare gli embedding su disco e riutilizzarli senza rielaborare il PDF
- **Selezione embedding dinamica**: usare OpenAI embeddings quando si sceglie GPT, Ollama embeddings quando si sceglie Phi-3
- **Gestione errori API**: aggiungere try/except con messaggi utente chiari per errori di autenticazione o rate limit
- **Upload multipli**: indicizzare più PDF in un unico vector store con metadati per filtrare per documento
- **Streaming delle risposte**: usare `llm.stream()` per mostrare la risposta token per token invece di aspettare la risposta completa
- **`.gitignore` per `.env`**: assicurarsi che il file con le chiavi reali non venga mai committato

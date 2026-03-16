🧠 AI Medical Chatbot (RAG-Based)

An AI-powered medical assistant that answers pharmacology and disease-related questions using medical textbooks and Retrieval-Augmented Generation (RAG).

The chatbot reads pharmacology books, converts them into vector embeddings, retrieves the most relevant medical context, and generates accurate responses using an LLM.

⸻

🚀 Features
	•	📚 Uses medical textbooks as a knowledge base
	•	🔎 Semantic search using vector embeddings
	•	🤖 AI-generated answers using Retrieval-Augmented Generation
	•	⚡ Fast document retrieval using Pinecone vector database
	•	🧠 Context-aware medical responses
	•	💬 Simple web chat interface using Flask
	•	🧩 Modular architecture for easy extension

  🧰 Tech Stack

>Backend= Python, Flask
>AI Framework= LangChain
>Embeddings= HuggingFace (all-MiniLM-L6-v2)
>Vector Database= Pinecone
>LLM=OpenAI / Local LLM
>Frontend=HTML, CSS, JavaScript
>Notebook Research= Jupyter

📂 Project Structure
AI-chatbot
│
├── app.py                 # Flask web server
├── store_index.py         # Creates embeddings and uploads to Pinecone
├── requirements.txt
├── setup.py
│
├── src
│   ├── helper.py          # PDF loading, chunking, embeddings
│   ├── prompt.py          # Prompt template for LLM
│   └── __init__.py
│
├── templates
│   └── chat.html          # Web chat interface
│
├── static                 # CSS / JS files
│
├── research
│   └── trials.ipynb       # Experimentation notebook
│
├── data                   # Medical books (local only)
│
└── README.md

⚠️ The data/ folder contains medical textbooks and is ignored in Git because large files cannot be uploaded to GitHub.

⚙️ Installation

1️⃣ Clone the repository
git clone https://github.com/Sarvesh-jha/AI-chatbot.git
cd AI-chatbot

2️⃣ Create Python virtual environment
python -m venv medibot

Activate it:

Mac / Linux
source medibot/bin/activate

Windows
medibot\Scripts\activate

3️⃣ Install dependencies
pip install -r requirements.txt

🔑 Environment Variables

Create a .env file in the project root.
OPENAI_API_KEY=your_openai_api_key
PINECONE_API_KEY=your_pinecone_api_key

📚 Add Medical Books

Place pharmacology or medical textbooks inside the data folder.

Examples:
data/
   KD_Tripathi_Pharmacology.pdf
   Netter_Pharmacology.pdf
These PDFs will be used as the knowledge base for the chatbot.

🧠 Build Vector Database

Run the indexing script:
python store_index.py

This will:
	1.	Load PDFs
	2.	Split text into chunks
	3.	Create embeddings
	4.	Store vectors in Pinecone

⸻

💬 Run the Chatbot

Start the Flask server:
python app.py

Open your browser:
http://localhost:8080
You will see the AI medical chatbot interface.

📌 Future Improvements
	•	Symptom → disease detection
	•	Drug interaction warnings
	•	Medicine composition lookup
	•	Local LLM support (Ollama / Llama 3)
	•	Better UI using React
	•	Streaming responses

   

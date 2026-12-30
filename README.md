# RAG Pipeline with LangChain

This is a simple backend API that lets users upload a PDF document and ask questions about it. It reads the PDF, turns the text into numbers (vectors), saves them in a database, and uses an AI model to answer questions based only on the uploaded file.

The app itself is deployed on Render and its API endpoints are consumed in the frontend of my [portfolio website](https://khemrajneupane.com).

## How It Works

- Upload a PDF: The server reads the PDF file and splits the text into smaller chunks.
- Create Embeddings: It uses Google Gemini (gemini-embedding-001) to convert those text chunks into 3072-dimension vectors. Embedding is also tested with HuggingFaceInferenceAPIEmbeddings, and OpenAIEmbeddings.
- Save to Database: The vectors are stored in a Pinecone serverless index.
- Ask Questions: When a user sends a question, the app finds the 5 most relevant chunks from Pinecone and sends them to a Groq LLM (openai/gpt-oss-120b) to generate an answer. It is also tested with ChatOpenAI LLM.

## Tools Used

- FastAPI: Web framework for building the API
- LangChain: Connects the PDF loader, text splitter, vector store, and LLM
- Google Generative AI: Creates text embeddings (with a small delay wrapper to stay within free-tier rate limits)
- Pinecone: Vector database for storing and searching document chunks
- Groq: Fast LLM inference for answering questions
- SlowAPI: Limits how many requests a user can send per minute

## API Endpoints

- POST /upload_pdf: Uploads a new PDF file, clears the old Pinecone data, and saves the new document vectors. (Requires X-API-Key header)
- POST /ask: Takes a JSON question ({"query": "your question"}) and returns an answer based on the PDF. (Requires X-API-Key header)
- DELETE /delete_index: Clears all stored vectors from the Pinecone index.

## Setup and Running Locally

- Clone the repository:

  ```sh
  git clone https://github.com/khemrajneupane/rag-pipeline-langchain.git
  cd rag-pipeline-langchain
  ```

- Install dependencies:

  ```sh
  pip install -r requirements.txt
  ```

- Create a .env file in the root folder and add your keys:
  ```env
  GROQ_API_KEY=your_groq_api_key
  GOOGLE_API_KEY=your_google_api_key
  PINECONE_API_KEY=your_pinecone_api_key
  PINECONE_INDEX=your_index_name
  API_KEY_PROTECTION=your_custom_secret_key
  ```

4. Start the server:

   ```sh
   uvicorn app:app --reload
   ```

   Open http://localhost:8000/docs in your browser to test the endpoints.

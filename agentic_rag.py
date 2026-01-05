import streamlit as st
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# LangChain Imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.tools import Tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

# Try to import HuggingFace embeddings as fallback
try:
    from langchain_community.embeddings import HuggingFaceEmbeddings
    HUGGINGFACE_AVAILABLE = True
except ImportError:
    HUGGINGFACE_AVAILABLE = False

# Page Configuration
st.set_page_config(
    page_title="Agentic RAG System",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS for better UI
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        padding: 1rem 0;
    }
    .stChatMessage {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🤖 Agentic RAG: PDF + Web + Math</div>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar Configuration
with st.sidebar:
    st.header("📁 Document Management")
    st.markdown("Upload PDF documents to create a knowledge base")
    
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type="pdf",
        accept_multiple_files=True,
        help="Upload one or more PDF files to search through"
    )
    
    st.markdown("---")
    st.header("⚙️ System Information")
    st.info("""
    **Available Tools:**
    - 📄 PDF Search (Vector DB)
    - 🌐 Web Search (Tavily)
    - 🔢 Calculator (Math)
    """)
    
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# Session State Initialization
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

# PDF Processing Function
@st.cache_resource
def process_pdfs(files):
    """Process multiple PDF files and create a FAISS vector store"""
    all_docs = []
    
    for idx, file in enumerate(files):
        # Save temporary file
        temp_path = f"temp_pdf_{idx}.pdf"
        with open(temp_path, "wb") as f:
            f.write(file.getbuffer())
        
        # Load PDF
        loader = PyPDFLoader(temp_path)
        docs = loader.load()
        all_docs.extend(docs)
        
        # Clean up temp file
        os.remove(temp_path)
    
    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    splits = text_splitter.split_documents(all_docs)
    
    # Create embeddings - try HuggingFace first, fallback to OpenAI
    try:
        if HUGGINGFACE_AVAILABLE:
            st.info("Using HuggingFace embeddings (free, local)")
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
        else:
            raise ImportError("HuggingFace not available")
    except Exception as e:
        st.warning(f"HuggingFace embeddings failed: {str(e)}")
        st.info("Falling back to OpenAI embeddings via OpenRouter")
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=os.getenv("OPENROUTER_API_KEY"),
            openai_api_base="https://openrouter.ai/api/v1"
        )
    
    # Create FAISS vector store
    vectorstore = FAISS.from_documents(splits, embeddings)
    
    return vectorstore, len(all_docs), len(splits)

# Process uploaded PDFs
if uploaded_files and not st.session_state.pdf_processed:
    with st.spinner("🔄 Processing PDFs and creating vector database..."):
        try:
            vectorstore, num_docs, num_chunks = process_pdfs(uploaded_files)
            st.session_state.vectorstore = vectorstore
            st.session_state.pdf_processed = True
            
            st.success(f"✅ Successfully processed {len(uploaded_files)} PDF(s)")
            st.info(f"📊 Created {num_chunks} chunks from {num_docs} pages")
        except Exception as e:
            st.error(f"❌ Error processing PDFs: {str(e)}")

# Tool 1: PDF Search (RAG)
def search_pdf(query: str) -> str:
    """Search through uploaded PDF documents using vector similarity"""
    if st.session_state.vectorstore is None:
        return "No PDF documents have been uploaded yet. Please upload a PDF first."
    
    try:
        retriever = st.session_state.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )
        docs = retriever.invoke(query)
        
        if not docs:
            return "No relevant information found in the uploaded PDFs."
        
        # Format the retrieved documents
        context = "\n\n".join([
            f"[Source {i+1}]: {doc.page_content}" 
            for i, doc in enumerate(docs)
        ])
        return f"Found relevant information in PDFs:\n\n{context}"
    
    except Exception as e:
        return f"Error searching PDFs: {str(e)}"

# Tool 2: Web Search (Tavily)
def search_web(query: str) -> str:
    """Search the internet for current information"""
    try:
        search_tool = TavilySearchResults(
            max_results=3,
            search_depth="advanced"
        )
        results = search_tool.invoke(query)
        
        if not results:
            return "No results found on the web."
        
        # Format search results
        formatted_results = []
        for i, result in enumerate(results):
            if isinstance(result, dict):
                title = result.get('title', 'No title')
                content = result.get('content', 'No content')
                url = result.get('url', 'No URL')
                formatted_results.append(
                    f"[Result {i+1}] {title}\n{content}\nSource: {url}"
                )
        
        return "\n\n".join(formatted_results)
    
    except Exception as e:
        return f"Error performing web search: {str(e)}"

# Tool 3: Calculator
def calculate(expression: str) -> str:
    """Evaluate mathematical expressions safely"""
    try:
        # Remove any whitespace and validate
        clean_expr = expression.strip().replace(" ", "")
        
        # Safe evaluation - only allow basic math operations
        allowed_chars = set("0123456789+-*/.()%** ")
        if not all(c in allowed_chars for c in expression):
            return "Invalid characters in expression. Only numbers and operators (+, -, *, /, **, %, parentheses) are allowed."
        
        # Evaluate using Python's eval with restricted namespace
        result = eval(clean_expr, {"__builtins__": {}}, {})
        return f"The result is: {result}"
    
    except ZeroDivisionError:
        return "Error: Division by zero"
    except SyntaxError:
        return "Error: Invalid mathematical expression syntax"
    except Exception as e:
        return f"Error calculating expression: {str(e)}"

# Define Tools for Agent
pdf_tool = Tool(
    name="PDF_Search",
    func=search_pdf,
    description=(
        "Use this tool to search through uploaded PDF documents. "
        "Input should be a specific question or topic you want to find in the PDFs. "
        "This tool searches using semantic similarity and returns relevant passages."
    )
)

web_tool = Tool(
    name="Web_Search",
    func=search_web,
    description=(
        "Use this tool to search the internet for current information, facts, or answers "
        "that are NOT available in the uploaded PDFs. Input should be a clear search query. "
        "This tool provides up-to-date information from the web."
    )
)

calculator_tool = Tool(
    name="Calculator",
    func=calculate,
    description=(
        "Use this tool to perform mathematical calculations. "
        "Input should be a valid mathematical expression like '25 * 4', '(100 + 50) / 2', or '2 ** 10'. "
        "Supports basic operations: +, -, *, /, ** (power), % (modulo), and parentheses."
    )
)

tools = [pdf_tool, web_tool, calculator_tool]

# Setup Agent
try:
    # Define ReAct prompt template manually (instead of pulling from hub)
    react_prompt_template = """Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""

    prompt = PromptTemplate(
        input_variables=["input", "agent_scratchpad", "tools", "tool_names"],
        template=react_prompt_template
    )
    
    # Initialize LLM using OpenRouter with a free model
    # Try multiple free models as fallback options
    free_models = [
        "mistralai/mistral-7b-instruct:free",
        "qwen/qwen-2-7b-instruct:free",
        "huggingfaceh4/zephyr-7b-beta:free",
        "meta-llama/llama-3.2-3b-instruct:free",
        "google/gemini-flash-1.5:free"
    ]
    
    llm = ChatOpenAI(
        model=free_models[0],  # Using Mistral 7B as primary
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.3,
        max_tokens=2000
    )
    
    # Create ReAct agent
    agent = create_react_agent(llm, tools, prompt)
    
    # Create agent executor
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=10,
        return_intermediate_steps=False
    )
    
    agent_ready = True

except Exception as e:
    st.error(f"⚠️ Error initializing agent: {str(e)}")
    st.info("Please ensure your OPENROUTER_API_KEY and TAVILY_API_KEY are set in the .env file")
    agent_ready = False

# Chat Interface
st.markdown("### 💬 Chat Interface")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if prompt_input := st.chat_input("Ask about your PDFs, search the web, or calculate something..."):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt_input})
    
    with st.chat_message("user"):
        st.markdown(prompt_input)
    
    # Generate response
    if agent_ready:
        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking and using tools..."):
                try:
                    # Execute agent
                    response = agent_executor.invoke({"input": prompt_input})
                    output_text = response["output"]
                    
                    st.markdown(output_text)
                    
                    # Add assistant response to history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": output_text
                    })
                
                except Exception as e:
                    error_msg = f"❌ Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg
                    })
    else:
        with st.chat_message("assistant"):
            st.error("Agent is not ready. Please check your API keys.")

# Instructions and Examples
with st.expander("📖 How to Use This System"):
    st.markdown("""
    ### Instructions:
    
    1. **Upload PDFs**: Use the sidebar to upload one or more PDF documents
    2. **Ask Questions**: Type your question in the chat input
    3. **Agent Decision**: The agent will automatically decide which tool(s) to use:
       - **PDF Search**: If the answer might be in your documents
       - **Web Search**: If it needs current information from the internet
       - **Calculator**: If it needs to perform calculations
    
    ### Example Questions:
    
    **PDF-related:**
    - "What are the main topics discussed in the uploaded document?"
    - "Summarize the key findings from the PDF"
    
    **Web Search:**
    - "What is the current price of Bitcoin?"
    - "Who won the latest Nobel Prize in Physics?"
    
    **Calculator:**
    - "What is 15% of 250?"
    - "Calculate (45 + 78) * 3.5"
    
    **Combined:**
    - "Based on the PDF, what is the percentage increase if we multiply the revenue by 1.25?"
    - "Search the web for the current exchange rate and convert 1000 USD to EUR"
    """)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "Powered by LangChain, FAISS, Tavily, and OpenRouter | "
    "Built with Streamlit 🚀"
    "</div>",
    unsafe_allow_html=True
)
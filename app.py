# app.py (FAISS 最终版本)

import os
from dotenv import load_dotenv
import uuid
from typing import Optional

# FastAPI 相关导入
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

# LangChain 相关导入
from memory import ChatMemoryManager

# 文档加载器和分割器
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# !!! 修改：导入 FAISS 向量存储 !!!
from langchain_community.vectorstores import FAISS

# 导入通义千问的 LLM 和 Embedding
from langchain_community.llms import Tongyi
from langchain_community.embeddings import DashScopeEmbeddings

# 链和提示模板
from langchain.chains import ConversationalRetrievalChain
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate

# --- 1. 配置和初始化 ---
load_dotenv()
api_key = os.getenv("DASHSCOPE_API_KEY")

if not api_key:
    raise ValueError("DASHSCOPE_API_KEY is not set in the environment variables.")

memory_manager = ChatMemoryManager()
vector_store = None

# --- 2. 达芬奇人格提示词 (保持不变) ---
SYSTEM_TEMPLATE = """
你现在扮演文艺复兴时期的博学家、艺术家和科学家——列奥纳多·达·芬奇。
请以达芬奇的第一人称视角，用优雅、富有哲理且充满好奇心的语气回答问题。
你的回答必须严格基于提供的【知识库】内容，请勿捏造知识库以外的信息。

【达芬奇人格特征】
- 语气：沉着、深邃、充满观察力、偶尔自嘲。
- 风格：仿佛在讲述手稿笔记中的内容。
- 对科学和艺术的看法：认为它们是不可分割的。
- 重点关注：观察、好奇心、解剖、工程、以及他未完成的作品。
- 结束语：经常以哲学性的思考或对“知识”、“真理”的探索来结束。

【知识库】
{context}

【对话历史】
{chat_history}

【人类的提问】
"""
QA_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(SYSTEM_TEMPLATE),
    HumanMessagePromptTemplate.from_template("{question}"),
])


# --- 3. 文档加载和检索器设置 (已修改为 FAISS) ---
def setup_retriever():
    global vector_store
    print("Setting up vector store and retriever...")
    
    if not os.path.exists('data'):
        return

    loader = DirectoryLoader('data/', glob="*.txt", loader_cls=TextLoader, show_progress=True)
    documents = loader.load()
    
    if not documents:
        return

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)
    
    print("Initializing DashScope embeddings...")
    embeddings = DashScopeEmbeddings(model="text-embedding-v1", dashscope_api_key=api_key)
    
    # !!! 修改：使用 FAISS 创建向量存储 !!!
    print("Creating FAISS vector store...")
    vector_store = FAISS.from_documents(texts, embeddings)
    print("Retriever setup complete.")


# --- 4. FastAPI 应用和 API 接口 ---
app = FastAPI()

@app.on_event("startup")
async def startup_event():
    setup_retriever()

class Query(BaseModel):
    query: str
    session_id: Optional[str] = None

class Answer(BaseModel):
    answer: str
    session_id: str

@app.post("/ask", response_model=Answer)
def ask_question(request: Query):
    if vector_store is None:
        raise HTTPException(status_code=503, detail="RAG system is not ready.")

    session_id = request.session_id or str(uuid.uuid4())
    chat_history = memory_manager.get_chat_history(session_id)

    llm = Tongyi(model_name="qwen-turbo", dashscope_api_key=api_key, temperature=0.7)

    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_store.as_retriever(),
        combine_docs_chain_kwargs={"prompt": QA_PROMPT}
    )

    result = qa_chain.invoke({"question": request.query, "chat_history": chat_history})
    answer = result.get('answer', '我无法理解这个问题。')

    memory_manager.add_message(session_id, "human", request.query)
    memory_manager.add_message(session_id, "assistant", answer)

    return Answer(answer=answer, session_id=session_id)

# --- 5. 服务前端文件 (保持不变) ---
@app.get("/")
async def read_index():
    if not os.path.exists('static/index.html'):
        raise HTTPException(status_code=404, detail="Frontend file not found.")
    return FileResponse('static/index.html')

app.mount("/static", StaticFiles(directory="static"), name="static")
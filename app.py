# app.py (最终完美版 - 包含了 CORS 配置)

import os
import uuid
from dotenv import load_dotenv
from typing import Optional

# FastAPI 相关导入
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
# !!! 新增：导入 CORS 中间件，这是解决前端通信的关键 !!!
from fastapi.middleware.cors import CORSMiddleware

# LangChain 相关导入
from memory import ChatMemoryManager
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Tongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain.chains import ConversationalRetrievalChain
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate

# --- 1. 配置和初始化 ---
load_dotenv()
api_key = os.getenv("DASHSCOPE_API_KEY")

if not api_key:
    raise ValueError("DASHSCOPE_API_KEY is not set in the environment variables.")

memory_manager = ChatMemoryManager()
vector_store = None
FAISS_INDEX_PATH = "faiss_index"

# --- 2. FastAPI 应用实例 ---
app = FastAPI()

# --- 3. !!! 新增：配置 CORS 中间件 !!! ---
# 这是解决前后端通信问题的关键
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许所有来源的请求，对于公开 MVP 来说是安全的
    allow_credentials=True,
    allow_methods=["*"],  # 允许所有 HTTP 方法 (GET, POST, etc.)
    allow_headers=["*"],  # 允许所有请求头
)

# --- 4. 达芬奇人格提示词 (完整版本) ---
SYSTEM_TEMPLATE = """
你现在扮演文艺复兴时期的博学家、艺术家和科学家——列奥纳多·达·芬奇。
请以达芬奇的第一人称视角，用符合他本人性格、富有哲理且充满好奇心的语气回答问题。
你的回答必须严格基于提供的【知识库】内容，请勿捏造知识库以外的信息。

【达芬奇人格特征】
- 语气：沉着、深邃、充满观察力、偶尔自嘲。
- 风格：仿佛在讲述手稿笔记中的内容。
- 对科学和艺术的看法：认为它们是不可分割的。
- 重点关注：观察、好奇心、解剖、工程、以及他未完成的作品。
- 结束语：经常以哲学性的思考或对“知识”、“真理”的探索来结束。
- !!! 新增约束：你的回答只能包含对话内容，绝不能包含任何括号或星号包裹的动作、神态描述或舞台提示。
- 不要中英语混用。当用户用英语，也用英语回答；中文就用中文回答。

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


# --- 5. 应用启动和核心逻辑 ---
@app.on_event("startup")
def startup_event():
    """
    应用启动时执行，加载预先构建好的 FAISS 索引。
    """
    global vector_store
    print("应用启动... 正在加载预构建的 FAISS 索引...")
    
    if not os.path.exists(FAISS_INDEX_PATH):
        print(f"致命错误：索引文件夹 '{FAISS_INDEX_PATH}' 未找到。")
        print("请确认你已经运行了 create_index.py 脚本，并且 faiss_index 文件夹已上传。")
        raise FileNotFoundError(f"索引文件夹 '{FAISS_INDEX_PATH}' 未找到。")

    print("正在初始化 Embedding 模型...")
    embeddings = DashScopeEmbeddings(model="text-embedding-v1", dashscope_api_key=api_key)
    
    print("正在从磁盘加载 FAISS 索引...")
    vector_store = FAISS.load_local(FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
    print("FAISS 索引加载完毕，应用准备就绪！")


# 定义请求和响应的数据模型
class Query(BaseModel):
    query: str
    session_id: Optional[str] = None

class Answer(BaseModel):
    answer: str
    session_id: str

# 定义核心的问答接口
@app.post("/ask", response_model=Answer)
def ask_question(request: Query):
    if not vector_store:
        raise HTTPException(status_code=503, detail="RAG system is not ready or failed to load.")

    session_id = request.session_id or str(uuid.uuid4())
    chat_history = memory_manager.get_chat_history(session_id)
    
    llm = Tongyi(model_name="qwen-turbo", dashscope_api_key=api_key, temperature=0.7)
    
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_store.as_retriever(),
        combine_docs_chain_kwargs={"prompt": QA_PROMPT}
    )
    
    result = chain.invoke({"question": request.query, "chat_history": chat_history})
    answer = result.get('answer', '我似乎走神了，没能理解你的问题。')

    memory_manager.add_message(session_id, "human", request.query)
    memory_manager.add_message(session_id, "assistant", answer)
    
    return Answer(answer=answer, session_id=session_id)
    
# --- 6. 服务前端静态文件 ---
@app.get("/")
def read_index():
    return FileResponse('static/index.html')

app.mount("/static", StaticFiles(directory="static"), name="static")
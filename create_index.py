# create_index.py

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import FAISS

print("开始加载 API Key...")
load_dotenv()
api_key = os.getenv("DASHSCOPE_API_KEY")
if not api_key:
    raise ValueError("未能找到 DASHSCOPE_API_KEY，请检查你的 .env 文件或 Codespaces secrets。")

FAISS_INDEX_PATH = "faiss_index"

print("开始加载文档...")
loader = DirectoryLoader('data/', glob="*.txt", loader_cls=TextLoader)
documents = loader.load()

print("开始分割文本...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
texts = text_splitter.split_documents(documents)

print("开始初始化 Embedding 模型...")
embeddings = DashScopeEmbeddings(model="text-embedding-v1", dashscope_api_key=api_key)

print("开始创建 FAISS 索引 (这一步会花几分钟，请耐心等待)...")
vector_store = FAISS.from_documents(texts, embeddings)

print("索引创建完毕，正在保存到磁盘...")
vector_store.save_local(FAISS_INDEX_PATH)

print(f"太棒了！索引已成功保存到文件夹：'{FAISS_INDEX_PATH}'")
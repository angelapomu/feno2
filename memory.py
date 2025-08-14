# memory.py (正确版本)

"""
聊天记忆管理模块
负责管理多个会话的对话历史记录
"""
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
from collections import defaultdict
import json

class ChatMemoryManager:
    """
    聊天记忆管理器，为每个会话维护独立的对话历史
    """
    
    def __init__(self, max_history_per_session: int = 20, session_timeout_hours: int = 24):
        """
        初始化记忆管理器
        """
        self.sessions: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.session_last_active: Dict[str, datetime] = {}
        self.max_history_per_session = max_history_per_session
        self.session_timeout = timedelta(hours=session_timeout_hours)
        print(f"初始化聊天记忆管理器：最大历史记录 {max_history_per_session} 条，会话超时 {session_timeout_hours} 小时")

    def add_message(self, session_id: str, role: str, content: str):
        """
        为指定会话添加消息
        """
        self._cleanup_expired_sessions()
        
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        }
        
        # --- 这是被修复的部分 ---
        # 下面的逻辑现在被正确地放在了 add_message 方法内部
        
        # 添加到会话历史
        self.sessions[session_id].append(message)
        
        # 更新最后活动时间
        self.session_last_active[session_id] = datetime.now()
        
        # 限制历史记录长度
        if len(self.sessions[session_id]) > self.max_history_per_session:
            self.sessions[session_id] = self.sessions[session_id][-self.max_history_per_session:]
        
        print(f"会话 {session_id[:8]}... 添加消息: {role} - {content[:50]}...")

    def get_chat_history(self, session_id: str) -> List[tuple[str, str]]:
        """
        获取指定会话的聊天历史 (格式适合LangChain)
        """
        self._cleanup_expired_sessions()
        
        if session_id not in self.sessions:
            return []
        
        history = []
        for message in self.sessions.get(session_id, []):
            if message["role"] == "human":
                history.append(("human", message["content"]))
            elif message["role"] == "assistant":
                history.append(("assistant", message["content"]))
        
        print(f"获取会话 {session_id[:8]}... 的历史记录，包含 {len(history)} 条消息")
        return history

    def clear_session(self, session_id: str):
        """
        清除指定会话的历史记录
        """
        if session_id in self.sessions:
            del self.sessions[session_id]
        if session_id in self.session_last_active:
            del self.session_last_active[session_id]
        print(f"已清除会话 {session_id[:8]}... 的历史记录")

    def _cleanup_expired_sessions(self):
        """
        内部方法：清理过期的会话
        """
        current_time = datetime.now()
        expired_sessions = [
            sid for sid, last_active in self.session_last_active.items()
            if current_time - last_active > self.session_timeout
        ]
        
        for session_id in expired_sessions:
            self.clear_session(session_id)
            print(f"清理过期会话: {session_id[:8]}...")

    # --- 以下是新增的管理和监控方法 ---

    def get_memory_stats(self) -> Dict[str, Any]:
        """
        获取内存使用统计
        """
        self._cleanup_expired_sessions()
        
        total_messages = sum(len(messages) for messages in self.sessions.values())
        total_sessions = len(self.sessions)
        
        return {
            "total_sessions": total_sessions,
            "total_messages": total_messages,
            "average_messages_per_session": total_messages / total_sessions if total_sessions > 0 else 0,
            "max_history_per_session": self.max_history_per_session,
            "session_timeout_hours": self.session_timeout.total_seconds() / 3600
        }

    # (其他辅助函数，如 get_chat_history_formatted, get_all_sessions 等可以保持原样，这里不再赘述)
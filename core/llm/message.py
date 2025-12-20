import dataclasses

ROLE_USER = "user"
ROLE_ASSISTANT = "assistant"
ROLE_SYSTEM = "system"
ROLE_TOOL = "tool"

TYPE_SETTING = "setting"
TYPE_CONTEXT = "context"
TYPE_REASONING = "reasoning"
TYPE_CONTENT = "content"

from typing import List

@dataclasses.dataclass
class MessageContent:
    type: str
    content: str = ""
    tool_calls: List = None
    tool_call_id: str = "unknown"
    metadata: dict = None

@dataclasses.dataclass
class Message:
    role: str
    contents: List[MessageContent]
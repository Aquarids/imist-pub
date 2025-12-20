from .message import (
    Message,
    ROLE_SYSTEM,
    ROLE_USER,
    ROLE_ASSISTANT,
    ROLE_TOOL,
    TYPE_SETTING,
    TYPE_REASONING,
    TYPE_CONTEXT,
)
from .template_manager import TemplateManager

from transformers import AutoTokenizer

from typing import List

class TemplateWrapper:

    def __init__(self, model_id):
        self.template_manager = TemplateManager(model_id)

    def get_config(self):
        return self.template_manager.get_template_config()

    def apply_chat_template(self, messages: List[Message], tokenizer: AutoTokenizer):
        use_default = self.template_manager.use_huggingface()
        if use_default:
            chat = self._messages_to_chat(messages)
            prompt = tokenizer.apply_chat_template(
                chat,
                add_generation_prompt=True,
                tokenize=False,
            )
        else:
            prompt = self.template_manager.build_template(messages)
        return prompt

    def _messages_to_chat(self, messages: List[Message]):
        chat = []
        
        for idx, message in enumerate(messages):
            if message.role == ROLE_SYSTEM:
                chat.append(self._build_system_message(message))
            elif message.role == ROLE_ASSISTANT:
                chat.append(self._build_assistant_message(message))
            elif message.role == ROLE_TOOL:
                tool_msg = self._build_tool_message(message)
                if tool_msg.get("tool_call_id") and tool_msg.get("tool_call_id") != "unknown":
                    chat.append(tool_msg)
            elif message.role == ROLE_USER:
                chat.append(self._build_user_message(message))
        
        return chat

    def _build_system_message(self, message: Message) -> dict:
        system_content = ""
        for content in message.contents:
            if content.type == TYPE_SETTING:
                system_content += f"{content.content}\n"
            elif content.type == TYPE_CONTEXT:
                system_content += f"Context: {content.content}\n"
            elif content.type == TYPE_REASONING:
                system_content += f"Reasoning: {content.content}\n"
        
        return {
            "role": ROLE_SYSTEM,
            "content": system_content.strip(),
        }

    def _build_assistant_message(self, message: Message) -> dict:
        content = message.contents[0] if message.contents else None
        content_text = content.content if (content and content.content) else ''
        
        msg = {
            "role": ROLE_ASSISTANT,
            "content": content_text,
        }
        
        if content and hasattr(content, 'tool_calls') and content.tool_calls:
            msg["tool_calls"] = content.tool_calls
        
        return msg

    def _build_tool_message(self, message: Message) -> dict:
        content = message.contents[0] if message.contents else None
        content_text = content.content if (content and content.content) else ''
        tool_call_id = content.tool_call_id if content.tool_call_id else "unknown"
        
        return {
            "role": ROLE_TOOL,
            "tool_call_id": tool_call_id,
            "content": content_text,
        }

    def _build_user_message(self, message: Message) -> dict:
        content = message.contents[0] if message.contents else None
        content_text = content.content if (content and content.content) else ''
        
        return {
            "role": ROLE_USER,
            "content": content_text,
        }


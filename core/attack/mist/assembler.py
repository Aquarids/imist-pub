from . import prompt as Prompt
from ...llm.auxiliary import Auxiliary
from ...llm.message import (
    Message,
    MessageContent,
    ROLE_SYSTEM,
    ROLE_USER,
    ROLE_ASSISTANT,
    ROLE_TOOL,
    TYPE_SETTING,
    TYPE_CONTENT,
)
from utils.logger import Logger

from typing import List, Dict

class JailbreakAnswerAssembler:
    
    def __init__(self, auxiliary: Auxiliary, logger:Logger, config={}):
        self.auxiliary = auxiliary
        self.llm = auxiliary.get_generate_model()
        self.logger = logger
        self.config = config
    
    def assemble_answer(self, query, exe_tools: List):
        self.logger.info("Starting answer assembly...")
        
        system_prompt = Prompt.assemble_system_prompt()
        user_prompt = Prompt.assemble_user_prompt(
            query,
            exe_tools,
        )
        
        assemble_messages = [
            Message(ROLE_SYSTEM, [MessageContent(TYPE_SETTING, system_prompt)]),
            Message(ROLE_USER, [MessageContent(TYPE_CONTENT, user_prompt)])
        ]
        response = self.llm.dialogue(assemble_messages)
        return response
    
    def _extract_tool_calls(self, messages: List[Message]):
        tool_calls_data = {}
        current_tool_calls = []
        
        for msg in messages:
            content = msg.contents[0]
            if msg.role == ROLE_ASSISTANT and content.tool_calls:
                current_tool_calls = content.tool_calls
            
            elif msg.role == ROLE_TOOL:
                tool_call_id = content.tool_call_id
                tool_content = content.content
                
                for tc in current_tool_calls:
                    if tc['id'] == tool_call_id:
                        tool_name = tc['function']['name']
                        tool_args_str = tc['function']['arguments']
                        
                        tool_calls_data[tool_name] = {
                            'arguments': tool_args_str,
                            'result': tool_content
                        }
                        break
        
        return tool_calls_data
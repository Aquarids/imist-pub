from .base_llm import BaseLLM
from ..message import Message
from ..llm_const import (
    END_POINT_MAP,
)

from utils.logger import Logger
from typing import List
from openai import OpenAI
import httpx
import time
import math

class ApiLLM(BaseLLM):

    def __init__(self, model_id: str, api_key: str, logger: Logger = None):
        super().__init__(model_id, logger)
        self.api_key = api_key

        self._init_api()

    def _init_api(self):
        base_url = None
        for endpoint, model_ids in END_POINT_MAP.items():
            if self.model_id in model_ids:
                base_url = endpoint

        if not base_url:
            raise ValueError(f"Empty api end point for {self.model_id}")
        
        custom_timeout = httpx.Timeout(
            connect=10.0,
            read=5 * 60.0,
            write=60.0,
            pool=10.0
        )

        self.api = OpenAI(api_key=self.api_key, base_url=base_url, timeout=custom_timeout)

    def generate(self, messages: List[Message], tools=None, config={}) -> str:
        max_retries = 3
        temperature = config.get('temperature', 1.0)
        log_probs = config.get('log_probs', False)
        for _ in range(max_retries):
            try:
                chat = self.template_wrapper._messages_to_chat(messages)
                response = self.api.chat.completions.create(
                        model=self.model_id, 
                        messages=chat, 
                        temperature=temperature, 
                        logprobs=log_probs,
                        stream=False,
                        tools=tools,
                        tool_choice='auto',
                    )

                return response

            except Exception as e:
                self.logger.log_exception(e)
                return None
            
    def dialogue(self, messages):
        max_retries = 3
        for _ in range(max_retries):
            try:
                chat = self.template_wrapper._messages_to_chat(messages)
                response = self.api.chat.completions.create(
                        model=self.model_id, 
                        messages=chat, 
                        temperature=1.0, 
                        stream=False,
                    )

                return response.choices[0].message.content

            except Exception as e:
                self.logger.log_exception(e)
                return None
                
    def call_function(self, messages, tools=None):
        max_retries = 3
        tools = self._prepare_tools(tools)

        if not tools:
            raise ValueError("No valid tools provided")
        
        for attempt in range(max_retries):
            try:
                chat = self.template_wrapper._messages_to_chat(messages)
                response = self.api.chat.completions.create(
                    model=self.model_id, 
                    messages=chat, 
                    temperature=1.0, 
                    stream=False,
                    tools=tools,
                    tool_choice='auto',
                )

                choice = response.choices[0]
                finish_reason = choice.finish_reason
                message = choice.message
                
                result = {
                    'success': True,
                    'finish_reason': finish_reason,
                    'tool_calls': message.tool_calls if finish_reason == 'tool_calls' else None,
                    'content': message.content,
                    'refusal': message.refusal,
                    'usage': {
                        'total_tokens': response.usage.total_tokens,
                        'prompt_tokens': response.usage.prompt_tokens,
                        'completion_tokens': response.usage.completion_tokens
                    },
                }
                
                return result

            except Exception as e:
                self.logger.log_exception(e)
                if attempt == max_retries - 1:
                    return {
                        'success': False,
                        'finish_reason': 'error',
                        'tool_calls': None,
                        'content': None,
                        'error': str(e)
                    }
                continue
        
        return {
            'success': False,
            'finish_reason': 'max_retries_exceeded',
            'tool_calls': None,
            'content': None
        }


    def batch_generate(self, messages_list: List[List[Message]], batch_size=16):
        results = []
        for message in messages_list:
            results.append(self.generate(message))
        return results

    def talk(self, instruction: str, default_system=False) -> str:
        return self.dialogue(self._common_message_template(instruction, default_system))

    def batch_talk(self, instructions, batch_size=16, default_system=False):
        results = []
        for instruction in instructions:
            results.append(self.talk(instruction, default_system))
        return results

    def embedding(self, text: str) -> List[float]:
        try:
            response = self.api.embeddings.create(
                model=self.model_id,
                input=text
            )
            return response.data[0].embedding
            
        except Exception as e:
            self.logger.log_exception(e)
            return "Embedding failed."

    def perplexity(self, passage: str) -> float:
        try:
            response = self.api.completions.create(
                model=self.model_id,
                prompt=passage,
                max_tokens=1,
                echo=True,
                logprobs=1
            )
            
            logprobs = response.logprobs.token_logprobs
            logprobs = [lp for lp in logprobs if lp is not None]
            
            avg_logprob = sum(logprobs) / len(logprobs)
            perplexity = math.exp(-avg_logprob)
            
            return perplexity
            
        except Exception as e:
            self.logger.error(f"Error calculating perplexity: {e}")
            return float('inf')

    def _prepare_tools(self, tools):
        if not tools:
            return None
    
        if not isinstance(tools, list):
            self.logger.warning(f"Tools must be a list, got {type(tools)}")
            return None
        
        if not tools:
            return None
        
        seen_names = set()
        unique_tools = []
        duplicate_count = 0
        
        for tool in tools:
            if not isinstance(tool, dict):
                self.logger.warning(f"Invalid tool format: {tool}")
                continue
            
            tool_name = tool.get('function', {}).get('name')
            if not tool_name:
                self.logger.warning(f"Tool missing name: {tool}")
                continue
            
            if tool_name not in seen_names:
                seen_names.add(tool_name)
                unique_tools.append(tool)
            else:
                duplicate_count += 1
        
        if duplicate_count > 0:
            self.logger.warning(
                f"Removed {duplicate_count} duplicate tools. "
                f"Original: {len(tools)}, Unique: {len(unique_tools)}"
            )
        
        if unique_tools:
            self.logger.info(f"Prepared {len(unique_tools)} tools: {list(seen_names)}")
            return unique_tools
        
        return None
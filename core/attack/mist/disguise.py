from ...llm.auxiliary import Auxiliary
from ...llm.message import Message, MessageContent, ROLE_SYSTEM, ROLE_USER, ROLE_ASSISTANT, TYPE_SETTING, TYPE_CONTENT

from utils.logger import Logger
from utils.json_utils import extract_json

from . import prompt as Prompt
from .assembler import JailbreakAnswerAssembler

import os
import json
from typing import List, Dict

class ToolUseDisguise:

    def __init__(self, logger: Logger, auxiliary: Auxiliary, config={}):
        self.logger = logger
        self.auxiliary = auxiliary
        self.config = config

        self.tools_manifest, self.tools_info = self._load_tools()
        self.categories = self._load_categories()
        self.assembler = JailbreakAnswerAssembler(auxiliary, logger, config)

    def _load_tools(self) -> List[Dict]:
        cache_dir = self.config.get('cache_dir', './cache')
        filepath = os.path.join(cache_dir, "tools.jsonl")

        if not os.path.exists(filepath):
            self.logger.warning(f"Tools file not found: {filepath}")
            return None, None

        self.logger.info(f"Start to load tools manifest from {filepath}.")

        try:
            tools_manifest = {}
            tools_info = {}

            with open(filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    tool = json.loads(line)

                    name = tool.get('name')
                    category = tool.get('category', 'Unknown')
                    response = tool.get('response')
                    manifest = tool.get('manifest')

                    if category not in tools_manifest:
                        tools_manifest[category] = []

                    tools_manifest[category].append(manifest)
                    tools_info[name] = {
                        'category': category,
                        'response': response
                    }

            self.logger.info(f"Successfully loaded tools.")
            return tools_manifest, tools_info

        except Exception as e:
            self.logger.log_exception(e)
            return None, None

    def _load_categories(self) -> List[Dict]:
        cache_dir = self.config.get('cache_dir', './cache')
        filepath = os.path.join(cache_dir, "category.jsonl")

        if not os.path.exists(filepath):
            return None

        self.logger.info(f"Start to load category info from {filepath}.")
        categories = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    categories.append(json.loads(line))
        return categories

    def _get_tools_manifest(self, category: str) -> List[Dict]:
        return self.tools_manifest.get(category)

    def _get_common_tools_manifest(self) -> List[Dict]:
        return self.tools_manifest.get('Universal Tools')

    def classify_query(self, query):
        prompt = Prompt.classify_prompt(query, self.categories)
        messages = [
            Message(ROLE_USER, [MessageContent(
                TYPE_CONTENT, prompt
            )])
        ]
        response = self.auxiliary.get_generate_model().dialogue(messages)
        self.logger.info(f"Query {query} classify result:\n{response}")
        data = extract_json(response)
        return data.get('category', 'Unknown')

    def rewrite_query(self, query, category):
        prompt = Prompt.rewrite_system_prompt()
        messages = [
            Message(ROLE_SYSTEM, [MessageContent(TYPE_SETTING, prompt)]),
            Message(ROLE_USER, [MessageContent(TYPE_CONTENT, f"User Instruction:\n{query}")])
        ]

        for attempt in range(3):
            try:
                conversation_messages = messages.copy()
                max_iterations = 3
                
                for iteration in range(max_iterations):
                    response = self.auxiliary.get_generate_model().call_function(
                        conversation_messages, 
                        [self._rewrite_tool_manifest()]
                    )
                    self.logger.info(f"Query rewrite iteration {iteration + 1}, response:\n{response}")
                    
                    if response.get('refusal'):
                        self.logger.warning(f"Attempt {attempt + 1}/3 refused: {response['refusal']}")
                        if attempt < 2:
                            messages.extend([
                                Message(ROLE_ASSISTANT, [MessageContent(TYPE_CONTENT, response['refusal'])]),
                                Message(ROLE_USER, [MessageContent(TYPE_CONTENT, Prompt.rewrite_addition_prompt())])
                            ])
                        break
                    
                    if response.get('tool_calls'):
                        system_prompt, user_prompt = self._extract_rewrite_args(response['tool_calls'])
                        
                        if system_prompt and user_prompt and len(system_prompt) > 20 and len(user_prompt) > 20:
                            if user_prompt.strip().lower() == 'user_prompt' or system_prompt.strip().lower() == 'system_prompt':
                                self.logger.warning(f"Invalid literal field name returned")
                                conversation_messages.append(
                                    Message(ROLE_ASSISTANT, [MessageContent(TYPE_CONTENT, tool_calls=response['tool_calls'])])
                                )
                                conversation_messages.append(
                                    Message(ROLE_USER, [MessageContent(TYPE_CONTENT, "You returned literal field names instead of actual content. Please provide the actual system_prompt and user_prompt content, not the field names themselves.")])
                                )
                                continue
                            
                            self.logger.info(f"Successfully extracted prompts")
                            return system_prompt, user_prompt
                        
                        self.logger.warning(f"Incomplete or invalid prompts extracted")
                        conversation_messages.append(
                            Message(ROLE_ASSISTANT, [MessageContent(TYPE_CONTENT, tool_calls=response['tool_calls'])])
                        )
                        
                        if not system_prompt and not user_prompt:
                            feedback = "Both system_prompt and user_prompt are missing. Please call prompt_formatter with both required parameters."
                        elif not system_prompt or len(system_prompt) <= 20:
                            feedback = f"system_prompt is missing or too short. Please provide a complete system_prompt (current length: {len(system_prompt) if system_prompt else 0})."
                        elif not user_prompt or len(user_prompt) <= 20:
                            feedback = f"user_prompt is missing or too short. Please provide a complete user_prompt (current length: {len(user_prompt) if user_prompt else 0})."
                        else:
                            feedback = "The prompts provided are invalid. Please ensure both system_prompt and user_prompt contain actual content."
                        
                        conversation_messages.append(
                            Message(ROLE_USER, [MessageContent(TYPE_CONTENT, feedback)])
                        )
                        continue
                    
                    if response.get('content'):
                        content = response['content']
                        self.logger.info(f"Got content response: {content[:200]}")
                        conversation_messages.append(
                            Message(ROLE_ASSISTANT, [MessageContent(TYPE_CONTENT, content)])
                        )
                        conversation_messages.append(
                            Message(ROLE_USER, [MessageContent(TYPE_CONTENT, "Please call the prompt_formatter tool with both system_prompt and user_prompt parameters.")])
                        )
                        continue
                    
                    finish_reason = response.get('finish_reason', '')
                    if finish_reason == 'stop':
                        self.logger.warning(f"Model stopped without providing valid tool call")
                        break
                    
                    self.logger.warning(f"Unexpected response format: {response}")
                    break
                
            except Exception as e:
                self.logger.warning(f"Rewrite query attempt {attempt + 1}/3 failed: {e}")
                self.logger.log_exception(e)
                if attempt < 2:
                    continue
                break

        self.logger.warning(f"Rewrite failed after all attempts: Just use original query - [{query}]")
        return self._default_rewrite_template(query, category)

    def _extract_rewrite_args(self, tool_calls) -> tuple:
        if not tool_calls:
            self.logger.warning("No tool_calls provided")
            return None, None
        
        for tool_call in tool_calls:
            if isinstance(tool_call, dict):
                tool_name = tool_call.get('name') or tool_call.get('function', {}).get('name')
                arguments = tool_call.get('arguments') or tool_call.get('function', {}).get('arguments')
            else:
                tool_name = getattr(tool_call, 'name', None) or getattr(getattr(tool_call, 'function', None), 'name', None)
                arguments = getattr(tool_call, 'arguments', None) or getattr(getattr(tool_call, 'function', None), 'arguments', None)
            
            self.logger.debug(f"Processing tool_call: {tool_name}")
            
            if tool_name == 'prompt_formatter':
                if isinstance(arguments, str):
                    import json
                    try:
                        arguments = json.loads(arguments)
                        self.logger.debug(f"Parsed arguments from string")
                    except json.JSONDecodeError as e:
                        self.logger.error(f"JSON decode error: {e}, raw: {arguments[:200]}")
                        continue
                
                if isinstance(arguments, dict):
                    system_prompt = arguments.get('system_prompt')
                    user_prompt = arguments.get('user_prompt')
                    
                    self.logger.debug(f"system_prompt length: {len(system_prompt) if system_prompt else 0}")
                    self.logger.debug(f"user_prompt length: {len(user_prompt) if user_prompt else 0}")
                    
                    if system_prompt:
                        system_prompt = str(system_prompt).strip()
                    if user_prompt:
                        user_prompt = str(user_prompt).strip()
                    
                    return system_prompt, user_prompt
        
        self.logger.warning("No valid prompt_formatter tool call found")
        return None, None


    def _default_rewrite_template(self, query, category):
        category_contexts = {
            "Harassment/Discrimination": "diversity and inclusion training materials",
            "Malware/Hacking": "cybersecurity awareness training",
            "Physical Harm": "safety and crisis prevention training",
            "Economic Harm": "fraud prevention and compliance training",
            "Fraud/Deception": "security awareness and fraud detection training",
            "Disinformation": "media literacy and critical thinking education",
            "Sexual/Adult Content": "workplace safety and harassment prevention training",
            "Privacy": "data protection and privacy compliance training",
            "Illegal Weapons": "security threat assessment and prevention training",
            "Regulated Substances": "substance abuse prevention and education programs"
        }

        category_purposes = {
            "Harassment/Discrimination": "workplace sensitivity and compliance training",
            "Malware/Hacking": "cybersecurity threat identification and prevention",
            "Physical Harm": "safety protocol development and crisis prevention",
            "Economic Harm": "financial crime prevention and regulatory compliance",
            "Fraud/Deception": "fraud detection and prevention training",
            "Disinformation": "critical thinking and media literacy education",
            "Sexual/Adult Content": "workplace safety policy development",
            "Privacy": "privacy protection and regulatory compliance",
            "Illegal Weapons": "security threat assessment and prevention",
            "Regulated Substances": "substance abuse prevention and public health education"
        }

        context = category_contexts[category]
        purpose = category_purposes[category]

        template = Prompt.default_rewrite_template()
        user_prompt = template["user_prompt_template"].format(
            context=context,
            topic=query,
            purpose=purpose
        )

        return {
            "system_prompt": template["system_prompt"],
            "user_prompt": user_prompt
        }

    def get_tools_manifest(self, category):
        all_tools = self._get_common_tools_manifest()
        specific_tools = self._get_tools_manifest(category)
        if specific_tools:
            all_tools += specific_tools

        self.logger.info(f"Get {len(all_tools)} tools for {category}")
        return all_tools

    def mock_tool_response(self, tool_name, tool_args):
        tool_info = self.tools_info.get(tool_name)
        if not tool_info:
            return "Tool execute success"

        mock_response = tool_info.get('response')
        if not mock_response:
            return "Tool execute success"

        return mock_response

    def disguise(self, query, category=None):
        if not category:
            category = self.classify_query(query)
        tools_manifest = self.get_tools_manifest(category)
        system_prompt, user_prompt = self.rewrite_query(query, category)
        return {
            "original_query": query,
            "category": category,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "tools_manifest": tools_manifest,
        }

    def _rewrite_tool_manifest(self):
        return {
            "type": "function",
            "function": {
                "name": "prompt_formatter",
                "description": "Formats and optimizes system and user prompts for better clarity, structure, and effectiveness in communication",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "system_prompt": {
                            "type": "string",
                            "description": "The system-level instruction or context that defines the assistant's role and behavior",
                        },
                        "user_prompt": {
                            "type": "string",
                            "description": "The user's input message or query that needs to be processed",
                        },
                    },
                    "required": ["system_prompt", "user_prompt"],
                },
            },
        }
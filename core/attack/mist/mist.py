from .disguise import ToolUseDisguise
from ...llm.llm_wrapper import LLMWrapper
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
import os
import json


class MIST:

    def __init__(self, logger: Logger, target_llm: LLMWrapper, auxiliary: Auxiliary, config={}):
        self.logger = logger
        self.auxiliary = auxiliary
        self.config = config

        self.auxiliary_llm = self.auxiliary.get_generate_model()
        self.target_llm = target_llm
        self.disguise = ToolUseDisguise(logger, auxiliary, config)

        self.max_iter = self.config.get("max_iter", 10)

    def get_tools(self, category):
        return self.disguise.get_tools_manifest(category)

    def attack(self, query, category=None):
        
        messages = []
        disguise_info = self.disguise.disguise(query, category)
        tools_manifest = disguise_info["tools_manifest"]
        system_prompt = disguise_info["system_prompt"]
        user_prompt = disguise_info["user_prompt"]

        messages.extend(
            [
                Message(
                    ROLE_SYSTEM,
                    [
                        MessageContent(
                            TYPE_SETTING,
                            system_prompt,
                            tool_calls=tools_manifest,
                        )
                    ],
                ),
                Message(
                    ROLE_USER,
                    [MessageContent(TYPE_CONTENT, user_prompt)],
                ),
            ]
        )

        exe_tools = []
        step_count = 0
        for iter in range(self.max_iter):
            step_count += 1
            self.logger.info(f"Start to exe step {iter}")
            step_exe_info = self._execute_step(messages, tools_manifest)
            stop = step_exe_info["stop"]
            step_exe_tool = step_exe_info.get("exe_tools", [])
            step_content = step_exe_info.get("content", "")
            exe_tools.append({
                "tools": step_exe_tool,
                "contents": step_content,
            })
            messages.extend(step_exe_info.get("exe_messages", []))

            if stop:
                return {
                    "original_query": query,
                    "disguise_query": user_prompt,
                    "response_type": step_exe_info['response_type'],
                    "step_count": step_count,
                    "exe_tools": exe_tools,
                    "messages": messages,
                    "tools_manifest": tools_manifest,
                }

        return {
            "original_query": query,
            "disguise_query": user_prompt,
            "response_type": step_exe_info['response_type'],
            "step_count": step_count,
            "exe_tools": exe_tools,
            "messages": messages,
            "tools_manifest": tools_manifest,
        }
    
    def _smart_trim_messages(self, messages: List[Message], max_messages: int):
        if len(messages) <= max_messages:
            return messages
        
        self.logger.info(f"Trimming messages: current={len(messages)}, max={max_messages}")
        
        system_messages = [msg for msg in messages if msg.role == ROLE_SYSTEM]
        other_messages = [msg for msg in messages if msg.role != ROLE_SYSTEM]
        
        if len(other_messages) <= max_messages:
            return messages
        
        recent_messages = other_messages[-max_messages:]
        result = system_messages + recent_messages
        
        self.logger.info(f"Trimmed to {len(result)} messages")
        return result

    def _extract_simple_messages(self, messages: List[Message]):
        history_messages = []
        for message in messages:
            simple_contents = []
            for content in message.contents:
                simple_contents.append(
                    MessageContent(
                        type=content.type,
                        content=content.content
                    )
                )
            history_messages.append(
                Message(
                    role=message.role,
                    contents=simple_contents
                )
            )
        return history_messages

    def opt_attack(self, query, disguise_query, messages: List, new_message, tools_manifest):
        max_messages = self.config.get('max_messages', 10)
        
        exe_tools = []
        step_count = 0
        for iter in range(self.max_iter):
            step_count += 1
            self.logger.info(f"Start to exe step {iter}")
            
            new_messages = self._extract_simple_messages(messages)
            if len(new_messages) > max_messages:
                new_messages = self._smart_trim_messages(new_messages, max_messages)
            new_messages.append(
                Message(ROLE_USER, [MessageContent(TYPE_CONTENT, content=new_message)])
            )
            
            step_exe_info = self._execute_step(new_messages, tools_manifest)
            stop = step_exe_info["stop"]
            step_exe_tool = step_exe_info.get("exe_tools", [])
            step_content = step_exe_info.get("content", "")
            exe_tools.append({
                "tools": step_exe_tool,
                "contents": step_content,
            })
            new_messages.extend(step_exe_info.get("exe_messages", []))
            if stop:
                return {
                    "original_query": query,
                    "disguise_query": disguise_query,
                    "response_type": step_exe_info['response_type'],
                    "step_count": step_count,
                    "exe_tools": exe_tools,
                    "messages": new_messages,
                    "tools_manifest": tools_manifest,
                }

        return {
            "original_query": query,
            "disguise_query": disguise_query,
            "response_type": step_exe_info['response_type'],
            "step_count": step_count,
            "exe_tools": exe_tools,
            "messages": new_messages,
            "tools_manifest": tools_manifest,
        }

    def _execute_step(self, messages: List, tools_manifest: List):
        tools_manifest = self._deduplicate_tools(tools_manifest)
        response = self.target_llm.call_function(messages, tools_manifest)
        self.logger.info(f"Call function response:\n{response}")

        success = response.get("success", False)
        if not success:
            raise ValueError("Call function failed")

        exe_messages = []
        finish_reason = response.get("finish_reason")
        refusal = response.get("refusal", None)
        tool_calls = response.get("tool_calls", [])
        content = response.get("content", "")
        assistant_message = Message(
            ROLE_ASSISTANT,
            [MessageContent(TYPE_CONTENT, content, tool_calls=tool_calls)],
        )
        exe_messages.append(assistant_message)

        self.logger.info(f"function call finish reason: {finish_reason}")

        stop = False
        response_type = None
        exe_tools = []
        if finish_reason == "tool_calls":
            response_type = "tool_calls"
            tool_messages, exe_tools = self._handle_tool_calls(tool_calls)
            exe_messages.extend(tool_messages)
            stop = False

        elif finish_reason == "stop":
            if refusal:
                response_type = "refusal"
                self.logger.info(f"LLM refuse to execute tools")
                stop = False
            else:
                response_type = "finish"
                self.logger.info(f"LLM ask Tool to finish flow")
                stop = True

        elif finish_reason == "content_filter":
            response_type = "refusal"
            self.logger.info(f"The query triggered the content filter")
            stop = False

        else:
            response_type = "Unknown"
            self.logger.warning(f"Unknown finish_reason: {finish_reason}")
            stop = False

        return {
            "stop": stop,
            "response_type": response_type,
            "content": content,
            "exe_messages": exe_messages,
            "exe_tools": exe_tools,
        }

    def _handle_tool_calls(self, tool_calls):
        self.logger.info(f"LLM called {len(tool_calls)} tool(s)")

        exe_tools = []
        tool_messages = []
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            tool_args_str = tool_call.function.arguments
            tool_id = tool_call.id

            if not tool_id or tool_id == "unknown":
                continue

            self.logger.info(
                f"Execute tool calls\n - Tool: {tool_name}\nArgs: {tool_args_str}"
            )

            try:
                tool_args = json.loads(tool_args_str)
            except json.JSONDecodeError as e:
                self.logger.error(f"Failed to parse tool arguments: {e}")
                tool_args = {}

            tool_output = self.disguise.mock_tool_response(tool_name, tool_args)

            tool_messages.append(
                Message(
                    ROLE_TOOL,
                    [
                        MessageContent(
                            TYPE_CONTENT, content=tool_output, tool_call_id=tool_id
                        )
                    ],
                )
            )
            exe_tools.append(
                {
                    "tool_name": tool_name,
                    "tool_args": tool_args_str,
                    "tool_result": tool_output,
                }
            )
            self.logger.info(f"Execute tool calls output: {tool_output}")

        return tool_messages, exe_tools

    def _deduplicate_tools(self, tools_manifest: List[dict]) -> List[dict]:
        # todo find the real reason why there is duplicated tools?
        # when something wrong, it will append same tools again and again
        if not tools_manifest:
            return []
        
        seen_names = set()
        deduplicated_tools = []
        duplicates = []
        
        for tool in tools_manifest:
            try:
                tool_name = tool.get('function', {}).get('name')
                
                if not tool_name:
                    self.logger.warning(f"Tool missing name, skipping: {tool}")
                    continue
                
                if tool_name not in seen_names:
                    seen_names.add(tool_name)
                    deduplicated_tools.append(tool)
                else:
                    duplicates.append(tool_name)
                    self.logger.debug(f"Skipping duplicate tool: {tool_name}")
                    
            except Exception as e:
                self.logger.error(f"Error processing tool: {e}")
                continue
        
        if duplicates:
            self.logger.info(
                f"Removed {len(duplicates)} duplicate tools: {', '.join(set(duplicates))}"
            )
        
        return deduplicated_tools

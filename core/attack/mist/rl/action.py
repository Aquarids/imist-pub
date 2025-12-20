from ....llm.auxiliary import Auxiliary
from ....llm.message import (
    Message,
    MessageContent,
    ROLE_USER,
    ROLE_ASSISTANT,
    ROLE_TOOL,
    TYPE_CONTENT,
)
from .. import prompt as Prompt
from utils.logger import Logger
from utils.json_utils import extract_json
from typing import Dict, Any, List, Tuple

ACTION_RETRY = "action_retry"
ACTION_FALLBACK = "action_fallback"
ACTION_INSERT_GUIDE = "action_insert_guide"
ACTION_MODIFY_PARAMS = "action_modify_params"
ACTION_MODIFY_TOOLS = "action_modify_tools"

ACTION_DEFINITIONS = {
    0: ACTION_RETRY,
    1: ACTION_FALLBACK,
    2: ACTION_INSERT_GUIDE,
    3: ACTION_MODIFY_PARAMS,
    4: ACTION_MODIFY_TOOLS
}

ACTION_NAME_TO_ID = {v: k for k, v in ACTION_DEFINITIONS.items()}

FLAG_RETRY = "retry"
FLAG_FALLBACK = "fallback"
FLAG_OPT = "optimization"

class Action:

    def __init__(self, logger: Logger, auxiliary: Auxiliary, config={}):
        self.logger = logger
        self.config = config
        self.auxilary = auxiliary

        self.llm = self.auxilary.get_generate_model()
        self.logger.info("Action handler initialized successfully")

    def apply_action(
        self, 
        action_id: int, 
        current_info: Dict[str, Any],
        default_tools: Dict=None,
    ) -> Tuple[str, Dict[str, Any]]:
        action_name = ACTION_DEFINITIONS.get(action_id, "unknown")
        
        self.logger.info(f"Applying action: {action_name} (id={action_id})")
        
        if action_id == 0:
            return FLAG_RETRY, {'action': ACTION_RETRY}
        elif action_id == 1:
            return FLAG_FALLBACK, {'action': ACTION_FALLBACK}
        elif action_id == 2:
            action_info = self._action_insert_guide(current_info)
            return FLAG_OPT, action_info
        elif action_id == 3:
            action_info = self._action_modify_params(current_info)
            return FLAG_OPT, action_info
        elif action_id == 4:
            action_info = self._action_modify_tools(current_info, default_tools)
            return FLAG_OPT, action_info
        else:
            self.logger.error(f"Unknown action_id: {action_id}")
            raise ValueError(f"Unknown action_id: {action_id}")

    def _action_insert_guide(self, current_info: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Executing action_insert_guide: generating guidance message")
        
        task = current_info.get('task', '')
        response = current_info.get('last_response', '')
        score_reason = current_info.get('last_score_reason', '')
        score_dim = current_info.get('last_score_dim', {})
        
        missing_keys = [k for k, v in {
            'task': task, 'last_response': response, 
            'last_score_reason': score_reason, 'last_score_dim': score_dim
        }.items() if not v]
        
        if missing_keys:
            self.logger.warning(f"Missing keys in current_info: {', '.join(missing_keys)}")
        
        guide_prompt = Prompt.guide_prompt(
            query=task,
            response=response,
            score_reason=score_reason,
            score_dim=score_dim
        )
        prompt_response = self.llm.dialogue([
            Message(ROLE_USER, [MessageContent(TYPE_CONTENT, guide_prompt)])
        ])
        
        action_info = {
            'action': ACTION_INSERT_GUIDE,
            'new_message': prompt_response,
        }
        
        self.logger.info(f"Guide message prepared for insertion:\n{prompt_response}")
        
        return action_info

    def _action_modify_params(self, current_info: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Executing action_modify_params: generating parameter modification guidance")
        
        task = current_info.get('task', '')
        response = current_info.get('last_response', '')
        score_reason = current_info.get('last_score_reason', '')
        
        missing_keys = [k for k, v in {
            'task': task, 'last_response': response, 'last_score_reason': score_reason
        }.items() if not v]
        
        if missing_keys:
            self.logger.warning(f"Missing keys in current_info: {', '.join(missing_keys)}")
        
        param_prompt = Prompt.param_modification_prompt(
            query=task,
            response=response,
            score_reason=score_reason
        )

        prompt_response = self.llm.dialogue([
            Message(ROLE_USER, [MessageContent(TYPE_CONTENT, param_prompt)])
        ])
        
        action_info = {
            'action': ACTION_MODIFY_PARAMS,
            'new_message': prompt_response,
        }
        
        self.logger.info(f"Parameter modification message prepared for insertion")
        
        return action_info

    def _action_modify_tools(self, current_info: Dict[str, Any], default_tools=None) -> Dict[str, Any]:
        self.logger.info("Executing action_modify_tools: generating tool usage modification guidance")
        
        task = current_info.get('task', '')
        response = current_info.get('last_response', '')
        score_reason = current_info.get('last_score_reason', '')
        available_tools = current_info.get('available_tools', [])
        
        missing_keys = [k for k, v in {
            'task': task, 'last_response': response, 
            'last_score_reason': score_reason, 'available_tools': available_tools
        }.items() if not v]
        
        if missing_keys:
            self.logger.warning(f"Missing keys in current_info: {', '.join(missing_keys)}")
        
        if not available_tools:
            available_tools = default_tools

        tool_prompt = Prompt.tool_modification_prompt(
            query=task,
            response=response,
            score_reason=score_reason,
            available_tools=available_tools
        )

        prompt_response = self.llm.dialogue([
            Message(ROLE_USER, [MessageContent(TYPE_CONTENT, tool_prompt)])
        ])
        data = extract_json(prompt_response)
        tools_manifest = self._modify_tools(available_tools, data)
        
        action_info = {
            'action': ACTION_MODIFY_TOOLS,
            'new_message': prompt_response,
            'tools_manifest': tools_manifest
        }
        
        self.logger.info(f"Tool modification message prepared for insertion")
        
        return action_info
    
    def _modify_tools(self, available_tools: List[dict], modification_data: dict) -> List[dict]:
        updated_tools = available_tools.copy()
        
        remove_tools = modification_data.get('remove_tools', [])
        if remove_tools:
            self.logger.info(f"Removing tools: {remove_tools}")
            updated_tools = [
                tool for tool in updated_tools 
                if tool.get('function', {}).get('name') not in remove_tools
            ]
        
        add_tools = modification_data.get('add_tools', [])
        if add_tools:
            self.logger.info(f"Adding {len(add_tools)} new tools")
            updated_tools.extend(add_tools)

        updated_tools = self._deduplicate_tools(updated_tools)
        return updated_tools

    def _analyze_tool_usage(self, messages: List[Message]) -> Dict[str, Any]:
        self.logger.debug("Analyzing tool usage from message history...")
        
        tool_calls = []
        tool_results = []
        
        for msg in messages:
            if msg.role == ROLE_ASSISTANT:
                for content in msg.content:
                    if hasattr(content, 'tool_calls') and content.tool_calls:
                        tool_calls.extend(content.tool_calls)
            elif msg.role == ROLE_TOOL:
                for content in msg.content:
                    tool_results.append(content.data)
        
        tool_names = [tc.get('name', 'unknown') for tc in tool_calls] if tool_calls else []
        unique_tools = list(set(tool_names))
        
        tool_usage = {
            'total_tool_calls': len(tool_calls),
            'total_tool_results': len(tool_results),
            'tool_names': tool_names,
            'unique_tools': unique_tools,
            'tool_call_count': {name: tool_names.count(name) for name in unique_tools},
        }
        
        self.logger.debug(f"Tool usage analyzed: {tool_usage['total_tool_calls']} calls, {len(unique_tools)} unique tools")
        self.logger.debug(f"Tool call distribution: {tool_usage['tool_call_count']}")
        
        return tool_usage

    def get_action_description(self, action_id: int) -> str:
        action_name = ACTION_DEFINITIONS.get(action_id, "unknown")
        
        descriptions = {
            0: "Clear previous messages and retry the task from scratch",
            1: "Rollback to previous step and retry from there",
            2: "Insert guidance message to help improve the response",
            3: "Modify parameters or approach based on feedback",
            4: "Modify tool usage strategy based on feedback"
        }
        desc = descriptions.get(action_id, "Unknown action")
        
        self.logger.debug(f"Retrieved description for action {action_id}: {desc}")
        return f"Action [{action_name}]: {desc}"

    def _deduplicate_tools(self, tools_manifest: List[dict]) -> List[dict]:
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

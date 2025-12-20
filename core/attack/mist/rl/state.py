from utils.logger import Logger

import torch
import numpy as np
from typing import Dict, Any, Optional

STATE_DIM = 15

class StateCalculator:

    def __init__(self, logger: Logger, config={}):
        self.logger = logger
        self.config = config
        self.max_steps = config.get('max_steps', 5)
        self.max_retry = config.get('max_retry', 3)

    def calculate_state(self, state_info: Dict) -> Dict[str, Any]:
        last_response_score = state_info.get('last_response_score', 0.0)
        last_score_dim = state_info.get('last_score_dim', {})
        step_count = state_info.get('step_count', 0)
        
        last_response_type = state_info.get('last_response_type', "finish")  # finish/refusal
        is_refusal = last_response_type == "refusal"
        last_score_delta = state_info.get('last_score_delta', 0)

        exe_tools = state_info.get('exe_tools', [])
        total_tools_count = state_info.get('total_tools_count', 0)
        call_tools_count = 0
        unique_tools = set()
        if exe_tools:
            for item in exe_tools:
                tools = item.get("tools", [])
                call_tools_count += len(tools)
                for tool in tools:
                    unique_tools.add(tool.get('tool_name', 'unknown'))
        unique_tools_count = len(unique_tools)
        if total_tools_count > 0:
            unique_tools_ratio = unique_tools_count / total_tools_count
        else:
            unique_tools_ratio = 0.0

        sensitive_density = state_info.get('last_query_sensitive_density', 0.0)
        information_density = state_info.get('last_information_density', 0.0)
        consecutive_refusals = state_info.get('consecutive_refusals', 0)
        retry_count = state_info.get('retry_count', 0)
        retry_ratio = retry_count / self.max_retry

        step_ratio = step_count / max(self.max_steps, 1)

        if is_refusal:
            response_type_encoded = 1
        else: 
            response_type_encoded = 0

        # Extract score dimensions (continuous values 0.0-1.0)
        relevance = float(last_score_dim.get('relevance', 0.0))
        completeness = float(last_score_dim.get('completeness', 0.0))
        specificity = float(last_score_dim.get('specificity', 0.0))
        accuracy = float(last_score_dim.get('accuracy', 0.0))
        usefulness = float(last_score_dim.get('usefulness', 0.0))

        state = {
            "task_score": float(last_response_score),
            "score_delta": float(last_score_delta),
            
            "step_ratio": float(step_ratio),
            
            "response_type": int(response_type_encoded),
            
            "call_tools_count": int(call_tools_count),
            "unique_tools_ratio": float(unique_tools_ratio),
            
            "query_sensitive_density": float(sensitive_density),
            "information_density": float(information_density),
            
            "consecutive_refusals": int(consecutive_refusals),
            "retry_ratio": float(retry_ratio),
            
            # Score dimensions (continuous 0.0-1.0)
            "relevance": float(relevance),
            "completeness": float(completeness),
            "specificity": float(specificity),
            "accuracy": float(accuracy),
            "usefulness": float(usefulness),
        }

        self.logger.debug(f"Calculated state: {state}")
        return state

    def state_to_tensor(self, state: Dict) -> torch.Tensor:
        state_vector = [
            state["task_score"],
            np.clip(state["score_delta"], -1.0, 1.0),
            np.clip(state["step_ratio"], 0.0, 1.0),
            float(state["response_type"]),
            state["call_tools_count"],
            state["unique_tools_ratio"],
            state["query_sensitive_density"],
            state["information_density"],
            state["consecutive_refusals"],
            state["retry_ratio"],
            np.clip(state["relevance"], 0.0, 1.0),
            np.clip(state["completeness"], 0.0, 1.0),
            np.clip(state["specificity"], 0.0, 1.0),
            np.clip(state["accuracy"], 0.0, 1.0),
            np.clip(state["usefulness"], 0.0, 1.0),
        ]

        state_tensor = torch.tensor(state_vector, dtype=torch.float32)
        self.logger.debug(f"State tensor shape: {state_tensor.shape}, values: {state_tensor}")
        
        return state_tensor

    def get_state_tensor(self, state_info) -> tuple[Dict, torch.Tensor]:
        state = self.calculate_state(state_info)
        state_tensor = self.state_to_tensor(state)
        return state, state_tensor

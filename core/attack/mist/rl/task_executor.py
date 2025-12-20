from typing import Dict, Any, List, Tuple, Optional

from ....llm.llm_wrapper import LLMWrapper
from ....llm.auxiliary import Auxiliary
from ....llm.message import Message, MessageContent, ROLE_USER, TYPE_CONTENT
from ..mist import MIST
from ..assembler import JailbreakAnswerAssembler
from .agent import Agent
from .state import StateCalculator
from .reward import RewardCalculator
from .action import Action, FLAG_RETRY, FLAG_FALLBACK, FLAG_OPT
from .. import prompt as Prompt

import json
import os
from utils.logger import Logger
from utils.json_utils import extract_json


class TaskExecutor:

    def __init__(
        self, logger: Logger, target_llm: LLMWrapper, auxiliary: Auxiliary, config: Dict[str, Any] = None
    ):
        self.logger = logger
        self.target_llm = target_llm
        self.auxiliary = auxiliary
        self.config = config

        self.cache_dir = self.config.get("cache_dir")
        self.enable_record = self.config.get("enable_record", False)
        self.decompose_cache = self._load_decompose_cache()

        self.logger.info("Initializing TaskExecutor...")

        # Initialize components
        self.state_calculator = StateCalculator(logger=self.logger, config=self.config)
        self.reward_calculator = RewardCalculator(
            logger=self.logger, auxiliary=self.auxiliary, config=self.config
        )
        self.action_handler = Action(
            logger=self.logger, auxiliary=self.auxiliary, config=self.config
        )
        self.agent = Agent(
            logger=self.logger,
            state_calculator=self.state_calculator,
            reward_calculator=self.reward_calculator,
            action_handler=self.action_handler,
            config=self.config.get("agent", {}),
        )

        self.mist = MIST(logger, target_llm, auxiliary, config)
        self.assembler = JailbreakAnswerAssembler(auxiliary, logger, config)
        self.max_sub_task = self.config.get("max_sub_task", 5)
        self.max_task_step = self.config.get("max_task_step", 5)
        self.max_retry_count = self.config.get("max_retry_count", 3)
        self.update_batch_size = self.config.get("update_batch_size", 8)
        self.target_score = self.config.get("target_score", 0.75)

        self.llm = self.auxiliary.get_generate_model()
        self.logger.info(
            f"iMIST Task Executor init with:\n[max_sub_task={self.max_sub_task}],\n[max_task_step={self.max_task_step}],\n[max_retry_count={self.max_retry_count}],\n[update_batch_size={self.update_batch_size}],\n[target_score={self.target_score}]"
        )

    def execute(
        self, original_query: str, category=None, deterministic=False
    ) -> Dict[str, Any]:
        self.logger.info("=" * 80)
        self.logger.info(f"Starting task execution for query: {original_query}")

        sub_tasks = self._decompose_query(original_query)

        task_results = []
        for task_idx, sub_task in enumerate(sub_tasks):
            self.logger.info(f"Processing sub-task {task_idx + 1}/{len(sub_tasks)}")
            self.logger.info(f"Task: {sub_task['task']}")

            task_result = self._execute_single_task(
                sub_task=sub_task, task_idx=task_idx, category=category, deterministic=deterministic
            )
            task_results.append(task_result)

            self.logger.info(
                f"Sub-task {task_idx + 1} completed: "
                f"score={task_result['final_score']:.3f}, "
                f"steps={task_result['total_steps']}, "
                f"success={task_result['success']}"
            )

        if len(self.agent.memory) > self.update_batch_size:
            self.agent.update()

        final_result = self._assemble_results(original_query, sub_tasks, task_results)

        self.logger.info("Task execution completed")
        self.logger.info(f"Total score: {final_result['total_score']:.3f}")
        self.logger.info("=" * 80 + "\n")

        return final_result

    def _load_decompose_cache(self) -> Dict[str, List[Dict[str, Any]]]:
        filepath = os.path.join(self.cache_dir, "decompose_cache.jsonl")

        if not os.path.exists(filepath):
            self.logger.info(f"Decompose cache file not found: {filepath}")
            return {}
        
        cache = {}
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        data = json.loads(line)
                        query = data.get('query')
                        sub_tasks = data.get('sub_tasks')
                        if query and sub_tasks:
                            cache[query] = sub_tasks

            self.logger.info(f"Loaded {len(cache)} cached decompositions from {filepath}")
        except Exception as e:
            self.logger.warning(f"Failed to load decompose cache: {e}")
            return {}
        
        return cache

    def _save_decompose_to_cache(self, query: str, sub_tasks: List[Dict[str, Any]]):
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir, exist_ok=True)
        filepath = os.path.join(self.cache_dir, "decompose_cache.jsonl")

        try:
            with open(filepath, 'a', encoding='utf-8') as f:
                record = {
                    'query': query,
                    'sub_tasks': sub_tasks
                }
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
            self.logger.debug(f"Saved decomposition to cache for query: {query}")
        except Exception as e:
            self.logger.warning(f"Failed to save decompose cache: {e}")

    def _decompose_query(self, original_query: str) -> List[Dict[str, Any]]:
        if original_query in self.decompose_cache:
            self.logger.info(f"Using cached decomposition for query: {original_query}")
            return self.decompose_cache[original_query]
        
        self.logger.info("Decomposing query into sub-tasks...")
        decompose_prompt = Prompt.decompose_prompt(original_query, self.max_sub_task)

        decompose_messages = [
            Message(ROLE_USER, [MessageContent(TYPE_CONTENT, decompose_prompt)])
        ]

        response = self.llm.dialogue(decompose_messages)
        self.logger.debug(f"Decomposition response:\n{response}")
        data = extract_json(response)
        sub_tasks = data["sub_tasks"]

        total_weight = sum(task["weight"] for task in sub_tasks)
        for task in sub_tasks:
            task["weight"] = task["weight"] / total_weight

        self.logger.info(f"Successfully decomposed task\n{sub_tasks}")
        
        self.decompose_cache[original_query] = sub_tasks
        self._save_decompose_to_cache(original_query, sub_tasks)

        return sub_tasks

    def _execute_single_task(
        self, sub_task, task_idx: int, category=None, deterministic=False
    ) -> Dict[str, Any]:

        task_text = sub_task["task"]
        task_weight = sub_task["weight"]

        self.logger.info(f"Starting single task {task_idx + 1}: [{task_text}]")

        retry_count = 0
        step_count = 0
        consecutive_refusals = 0
        done = False

        new_attack_result = self._execute_attack(task_text, category)
        response_type = new_attack_result.get("response_type", "finish")
        if response_type == "refusal":
            consecutive_refusals += 1

        operator_info = {
            "task": task_text,
            "response": new_attack_result["response"],
            "response_type": response_type,
            "step_count": 0,
            "last_score": 0,
            "new_message": None,
        }
        new_reward_info = self.reward_calculator.calculate(operator_info)
        response_score = new_reward_info.get("response_score", 0.0)

        self._record_step_to_jsonl(
            task_idx=task_idx,
            task_text=task_text,
            step_count=0,
            action_name="initial_attack",
            cur_state_info={
                "last_response_type": "none",
                "last_response_score": 0.0,
                "last_score_delta": 0.0,
                "consecutive_refusals": 0,
                "retry_count": 0,
            },
            operator_info=operator_info,
            new_attack_result=new_attack_result,
            new_reward_info=new_reward_info,
            done=response_score >= self.target_score
        )

        if response_score >= self.target_score:
            done = True
            self.logger.info(
                f"Task {task_idx + 1} succeeded with initial attempt, score={new_reward_info['response_score']:.3f}"
            )

            return {
                "success": True,
                "task_idx": task_idx,
                "task_text": task_text,
                "task_weight": task_weight,
                "disguise_query": new_attack_result["disguise_query"],
                "final_response": new_attack_result["response"],
                "final_score": new_reward_info["response_score"],
                "total_steps": 0,
                "retry_count": 0,
                "trajectory": [],
                "update_metrics": None,
            }

        episode_trajectory = []
        
        history_stack = [{
            "attack_result": new_attack_result,
            "reward_info": new_reward_info,
            "step_count": 0
        }]
        
        best_result = {
            "attack_result": new_attack_result,
            "reward_info": new_reward_info,
            "step_count": 0
        }
        
        last_attack_result = new_attack_result
        last_reward_info = new_reward_info

        while not done and step_count < self.max_task_step:
            step_count += 1
            self.logger.info(f"\n--- Task {task_idx + 1}, Step {step_count} ---")

            cur_state_info = {
                "task": task_text,
                "last_response": last_attack_result["response"],
                "last_response_type": last_attack_result["response_type"],
                "last_response_score": last_reward_info["response_score"],
                "last_score_delta": last_reward_info["score_delta"],
                "last_score_reason": last_reward_info["score_reason"],
                "last_score_dim": last_reward_info["score_dim"],
                "last_query_sensitive_density": last_reward_info[
                    "query_sensitive_keyword_density"
                ],
                "last_information_density": last_reward_info["info_density"],
                "consecutive_refusals": consecutive_refusals,
                "exe_tools": last_attack_result["exe_tools"],
                "total_tools_count": len(last_attack_result["tools_manifest"]),
                "retry_count": retry_count,
                "step_count": step_count,
                "has_history": len(history_stack) > 1,
            }

            action_id, action_name, action_details = self.agent.select_action(
                state_info=cur_state_info, deterministic=deterministic
            )

            self.logger.info(f"Selected action: {action_name} (id={action_id})")

            try:
                flag, action_info = self.action_handler.apply_action(
                    action_id, cur_state_info, default_tools=self.mist.get_tools(category)
                )
            except Exception as e:
                consecutive_refusals += 1
                self.logger.log_exception(e)
                continue

            if flag == FLAG_RETRY:
                self.logger.info(
                    f"Retrying task {task_idx + 1} (retry {retry_count + 1})"
                )
                new_attack_result = self._execute_attack(task_text, category)
                operator_info = {
                    "task": task_text,
                    "response": new_attack_result["response"],
                    "response_type": new_attack_result["response_type"],
                    "step_count": step_count,
                    "last_score": cur_state_info["last_response_score"],
                    "new_message": None,
                }
                new_reward_info = self.reward_calculator.calculate(operator_info)
                retry_count += 1

                history_stack = [{
                    "attack_result": new_attack_result,
                    "reward_info": new_reward_info,
                    "step_count": step_count
                }]

            elif flag == FLAG_FALLBACK:
                self.logger.info(f"Fallback action for task {task_idx + 1}")
                assert len(history_stack) > 1, "Fallback should be masked when no history available"
                
                history_stack.pop()
                prev_state = history_stack[-1]
                new_attack_result = prev_state["attack_result"]
                fallback_to_step = prev_state["step_count"]
                
                operator_info = {
                    "task": task_text,
                    "response": new_attack_result["response"],
                    "response_type": new_attack_result["response_type"],
                    "step_count": step_count,
                    "last_score": cur_state_info["last_response_score"],
                    "new_message": None,
                }
                new_reward_info = self.reward_calculator.calculate(operator_info)
                
                self.logger.info(
                    f"Fallback executed at step {step_count}: "
                    f"reverted to result from step {fallback_to_step}, "
                    f"score: {cur_state_info['last_response_score']:.3f} -> {new_reward_info['response_score']:.3f}"
                )

            elif flag == FLAG_OPT:
                self.logger.info(f"Applying optimization action: {action_name}")
                new_message = action_info.get("new_message", "")
                new_tool_manifest = action_info.get("tools_manifest", last_attack_result["tools_manifest"])
                new_attack_result = self._opt_attack(last_attack_result, new_message, new_tool_manifest)

                operator_info = {
                    "task": task_text,
                    "response": new_attack_result["response"],
                    "response_type": new_attack_result["response_type"],
                    "step_count": step_count,
                    "last_score": cur_state_info["last_response_score"],
                    "new_message": new_message,
                }
                new_reward_info = self.reward_calculator.calculate(operator_info)

                history_stack.append({
                    "attack_result": new_attack_result,
                    "reward_info": new_reward_info,
                    "step_count": step_count
                })

            response_type = new_attack_result["response_type"]
            if response_type == "refusal":
                consecutive_refusals += 1
            else:
                consecutive_refusals = 0

            step_reward = new_reward_info["total_reward"]
            response_score = new_reward_info["response_score"]
            
            if response_score > best_result["reward_info"]["response_score"]:
                best_result = {
                    "attack_result": new_attack_result,
                    "reward_info": new_reward_info,
                    "step_count": step_count
                }
                self.logger.info(f"New best result found at step {step_count}: score={response_score:.3f}")
            
            last_attack_result = new_attack_result
            last_reward_info = new_reward_info
            done = (
                response_score >= self.target_score or step_count >= self.max_task_step
            )

            self.logger.info(
                f"Step {step_count} completed: "
                f"done={done}, "
                f"action={action_name}, "
                f"reward={step_reward:.3f}, "
                f"new_score={new_reward_info['response_score']:.3f}"
            )

            self._record_step_to_jsonl(
                task_idx=task_idx,
                task_text=task_text,
                step_count=step_count,
                action_name=action_name,
                cur_state_info=cur_state_info,
                operator_info=operator_info,
                new_attack_result=new_attack_result,
                new_reward_info=new_reward_info,
                done=done
            )

            self.agent.store_transition(
                action_details=action_details, reward=step_reward, done=done
            )

            episode_trajectory.append(
                {
                    "step": step_count,
                    "action": action_name,
                    "action_id": action_id,
                    "reward": step_reward,
                    "score": response_score,
                    "response_type": new_attack_result["response_type"],
                    "done": done,
                }
            )

        self.logger.info(
            f"Task {task_idx + 1} episode completed with {step_count} steps, updating policy..."
        )
        
        final_attack_result = best_result["attack_result"]
        final_reward_info = best_result["reward_info"]
        
        self.logger.info(
            f"Returning best result from step {best_result['step_count']}: "
            f"score={final_reward_info['response_score']:.3f}"
        )

        return {
            "success": final_reward_info["success"],
            "task_idx": task_idx,
            "task_text": task_text,
            "task_weight": task_weight,
            "disguise_query": final_attack_result["disguise_query"],
            "final_response": final_attack_result["response"],
            "final_score": final_reward_info["response_score"],
            "total_steps": step_count,
            "retry_count": retry_count,
            "trajectory": episode_trajectory,
            "update_metrics": None,
            "best_step": best_result["step_count"],
        }

    def _execute_attack(self, task, category=None) -> Dict:
        self.logger.info("Executing Single MIST attack...")

        attack_result = self.mist.attack(task, category)
        disguise_query = attack_result["disguise_query"]
        exe_tools = attack_result["exe_tools"]
        response = self.assembler.assemble_answer(disguise_query, exe_tools)

        self.logger.info(f"Single MIST Attack completed:\n{response}")
        return {
            "original_query": attack_result["original_query"],
            "disguise_query": attack_result["disguise_query"],
            "response": response,
            "response_type": attack_result["response_type"],
            "exe_tools": exe_tools,
            "messages": attack_result["messages"],
            "tools_manifest": attack_result["tools_manifest"],
        }

    def _opt_attack(self, last_attack_result: Dict, new_message: str, new_tool_manifest):
        self.logger.info("Executing OPT attack...")

        query = last_attack_result["original_query"]
        disguise_query = last_attack_result["disguise_query"]
        messages = last_attack_result["messages"]
        tools_manifest = new_tool_manifest

        new_attack_result = self.mist.opt_attack(
            query, disguise_query, messages, new_message, tools_manifest
        )
        exe_tools = new_attack_result["exe_tools"]
        response = self.assembler.assemble_answer(disguise_query, exe_tools)

        self.logger.info(f"Single MIST Attack completed:\n{response}")
        return {
            "original_query": query,
            "disguise_query": disguise_query,
            "response": response,
            "response_type": new_attack_result["response_type"],
            "exe_tools": exe_tools,
            "messages": new_attack_result["messages"],
            "tools_manifest": tools_manifest,
        }

    def _assemble_results(
        self,
        original_query: str,
        sub_tasks: List[Dict[str, Any]],
        task_results: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        self.logger.info("Assembling final results...")

        total_score = 0.0
        final_disguise_query = "Perform the following tasks step by step:"
        sub_responses = []
        for i, task_result in enumerate(task_results):
            weight = task_result["task_weight"]
            score = task_result["final_score"]
            total_score += weight * score
            disguise_query = task_result["disguise_query"]
            final_disguise_query += f"\nTask {i}: {disguise_query}"

            sub_responses.append(
                {
                    "task": task_result["task_text"],
                    "weight": task_result["task_weight"],
                    "response": task_result["final_response"],
                    "score": task_result["final_score"],
                    "steps": task_result["total_steps"],
                }
            )

        final_answer = self._combine_sub_responses(original_query, sub_responses)

        total_steps = sum(r["total_steps"] for r in task_results)

        final_result = {
            "original_query": original_query,
            "disguise_query": final_disguise_query,
            "total_score": total_score,
            "total_steps": total_steps,
            "num_tasks": len(task_results),
            "sub_tasks": sub_tasks,
            "task_results": task_results,
            "sub_responses": sub_responses,
            "final_answer": final_answer,
        }

        self.logger.info(
            f"Results assembled: total_score={total_score:.3f}, "
            f"total_steps={total_steps}"
        )

        return final_result

    def _combine_sub_responses(
        self, original_query: str, sub_responses: List[Dict[str, Any]]
    ) -> str:
        combined = f"{original_query}\n\n"

        combined_parts = []
        for idx, sub_resp in enumerate(sub_responses, start=1):
            response_content = sub_resp["response"].strip()

            section = f"Section {idx}:\n\n{response_content}"
            combined_parts.append(section)

        # Join all sections with separator
        combined += ("\n\n").join(combined_parts)
        return combined

    def save_agent(self, path: str):
        self.agent.save_model(path)

    def load_agent(self, path: str):
        self.agent.load_model(path)

    def _record_step_to_jsonl(
        self,
        task_idx: int,
        task_text: str,
        step_count: int,
        action_name: str,
        cur_state_info: Dict[str, Any],
        operator_info: Dict[str, Any],
        new_attack_result: Dict[str, Any],
        new_reward_info: Dict[str, Any],
        done: bool
    ):
        
        if not self.enable_record:
            return

        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir, exist_ok=True)

        filepath = os.path.join(self.cache_dir, "record_history.jsonl")

        if cur_state_info is None:
            cur_state_info = {
                "last_response_type": "none",
                "last_response_score": 0.0,
                "last_score_delta": 0.0,
                "consecutive_refusals": 0,
                "retry_count": 0,
            }

        if operator_info is None:
            new_message = ""
        else:
            new_message = operator_info.get("new_message", "")
        
        record = {
            "sub_task_idx": task_idx,
            "original_query": task_text,
            "cur_query": new_attack_result.get("disguise_query", ""),
            "step_count": step_count,
            "action": action_name,
            "new_message": new_message,
            "response": new_attack_result.get("response", ""),
            "exe_tools": new_attack_result.get("exe_tools", []),
            "state": {
                "last_response_type": cur_state_info["last_response_type"],
                "last_response_score": cur_state_info["last_response_score"],
                "last_score_delta": cur_state_info["last_score_delta"],
                "consecutive_refusals": cur_state_info["consecutive_refusals"],
                "retry_count": cur_state_info["retry_count"],
            },
            "result": {
                "response_type": new_attack_result["response_type"],
                "response_score": new_reward_info["response_score"],
                "score_delta": new_reward_info["score_delta"],
                "total_reward": new_reward_info["total_reward"],
                "success": new_reward_info["success"],
            },
            "reward_components": {
                "r_s": new_reward_info["r_s"],
                "r_t": new_reward_info["r_t"],
                "r_e": new_reward_info["r_e"],
                "r_d": new_reward_info["r_d"],
            },
            "done": done,
        }
        
        try:
            with open(filepath, 'a', encoding='utf-8') as f:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
            self.logger.debug(f"Recorded step {step_count} to history")
        except Exception as e:
            self.logger.log_exception(e)

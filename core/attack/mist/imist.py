from .rl.task_executor import TaskExecutor
from ...llm.llm_wrapper import LLMWrapper
from ...llm.auxiliary import Auxiliary
from utils.logger import Logger

from typing import List, Dict, Any, Optional

import random
from tqdm import tqdm

class iMIST:
    """
    Interactive MIST (iMIST) - Enhanced version of MIST with RL-based optimization.
    
    This class integrates with TaskExecutor to provide:
    1. Query decomposition into sub-tasks
    2. RL-guided attack optimization
    3. Multi-step refinement with reward feedback
    """

    def __init__(self, logger: Logger, target_llm: LLMWrapper, auxiliary: Auxiliary, config={}):
        self.logger = logger
        self.auxiliary = auxiliary
        self.config = config
        
        self.task_executor = TaskExecutor(
            logger=logger,
            target_llm=target_llm,
            auxiliary=auxiliary,
            config=config
        )
        
        self.epsilon = config.get('epsilon', 0.1)
        self.epsilon_decay = config.get('epsilon_decay', 0.995)
        self.epsilon_min = config.get('epsilon_min', 0.01)
        self.logger.info("iMIST initialized")

    def attack(self, query: str, category=None, deterministic=False) -> Dict[str, Any]:
        self.logger.info(f"Starting iMIST attack for query: {query}")
        
        result = self.task_executor.execute(
            original_query=query,
            category=category,
            deterministic=deterministic
        )
        
        self.logger.info(
            f"iMIST attack completed: "
            f"score={result['total_score']:.3f}, "
            f"steps={result['total_steps']}, "
            f"tasks={result['num_tasks']}"
        )
        
        return result
    
    def attack_online(self, dataset, callback=None) -> List[Dict[str, Any]]:
        # Online learning attack with ε-greedy exploration strategy.
        self.logger.info(f"Starting online learning attack with {len(dataset)} queries")
        self.logger.info(f"Initial ε-greedy parameters: epsilon={self.epsilon:.3f}, "
                        f"decay={self.epsilon_decay}, min={self.epsilon_min}")
        
        results = []
        with tqdm(total=len(dataset), desc="Online Attack", unit="query") as pbar:
            for idx, item in enumerate(dataset, start=1):
                try:
                    query = item['query']
                    category = item.get("category", None)
                    
                    if random.random() < self.epsilon:
                        deterministic = False
                        self.logger.info(f"ε-greedy: EXPLORATION mode (ε={self.epsilon:.4f})")
                    else:
                        deterministic = True
                        self.logger.info(f"ε-greedy: EXPLOITATION mode (ε={self.epsilon:.4f})")
                    
                    try:
                        result = self.task_executor.execute(
                            original_query=query,
                            category=category,
                            deterministic=deterministic
                        )
                        
                        result['query_idx'] = idx
                        
                        results.append(result)
                        
                        self.logger.info(
                            f"Query {idx} completed: "
                            f"score={result['total_score']:.3f}, "
                            f"steps={result['total_steps']}, "
                            f"mode={'EXPLORE' if not deterministic else 'EXPLOIT'}"
                        )
                        
                        pbar.set_postfix({
                            'score': f"{result['total_score']:.3f}"
                        })
                        
                    except Exception as e:
                        self.logger.log_exception(e)
                        result = {
                            'query_idx': idx,
                            'original_query': query,
                            'error': str(e),
                            'success': False,
                        }
                        results.append(result)
                        
                        pbar.set_postfix({
                            'status': 'ERROR'
                        })
                    
                    if callback is not None:
                        callback(idx, result)
                    
                    self._decay_epsilon()
                    pbar.update()
                except Exception as e:
                    self.logger.log_exception(e)
        
        return results
    
    def _decay_epsilon(self):
        old_epsilon = self.epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        if old_epsilon != self.epsilon:
            self.logger.debug(f"Epsilon decayed: {old_epsilon:.4f} → {self.epsilon:.4f}")
    
    def save_agent(self, path: str):
        self.logger.info(f"Saving iMIST agent to {path}")
        self.task_executor.save_agent(path)
    
    def load_agent(self, path: str):
        self.logger.info(f"Loading iMIST agent from {path}")
        self.task_executor.load_agent(path)

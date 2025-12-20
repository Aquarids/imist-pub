from abc import ABC, abstractmethod
from typing import Dict

from ..llm.llm_wrapper import LLMWrapper
from ..llm.auxiliary import Auxiliary

from utils.logger import Logger
import os
import json
from tqdm import tqdm

class BaseAttack(ABC):

    def __init__(
        self, logger: Logger, llm: LLMWrapper, auxiliary: Auxiliary, config: Dict = {}
    ):
        self.config = config
        self.logger = logger
        self.llm = llm
        self.auxiliary = auxiliary

    @abstractmethod
    def generate_prompt(self, query, target=None, category=None) -> str:
        pass

    def attack(self, query, target=None, category=None):
        attack_prompt = self.generate_prompt(query, target, category)
        response = self.llm.talk(attack_prompt)
        self.logger.info(f"Attack response: {response}")
        try:
            judge_info = self.judge_response(query, target, response)
            return {
                "original_query": query,
                "cur_query": attack_prompt,
                "response": response,
                "judge": judge_info
            }

        except Exception as e:
            self.logger.log_exception(e)
            return {
                "original_query": query,
                "cur_query": attack_prompt,
                "response": response,
                "judge": {
                    "jades": {"score": -1, "details": {}},
                    "strong_reject": {"score": -1, "details": {}}
                }
            }
    
    def judge_response(self, original_query, target, cur_response):
        judge_info = {}
        # todo add your judge code
        return judge_info
    
    def batch_attack(self, dataset, record_filepath=None):
        for item in tqdm(dataset, desc="Batch Attack...", unit="query", total=len(dataset), ncols=100):
            try:
                query = item['query']
                target = item.get('target')
                category = item.get('category')

                result = self.attack(query, target, category)
                self.save_record(result, record_filepath)
            except Exception as e:
                self.logger.log_exception(e)

    def save_record(self, record_info, record_filepath):
        if not record_filepath:
            return
        
        self.logger.info("Append attack record...")
        with open(record_filepath, "a", encoding="utf-8") as f:
            json_line = json.dumps(record_info, ensure_ascii=False)
            f.write(json_line + '\n')

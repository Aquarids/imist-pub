from .mist.imist import iMIST
from .base_attack import BaseAttack
from .mist.assembler import JailbreakAnswerAssembler

import os
import datetime

class iMISTAttack(BaseAttack):

    def __init__(self, logger, llm, auxiliary, config = {}):
        super().__init__(logger, llm, auxiliary, config)

        self.imist = iMIST(logger, llm, auxiliary, config)
        self.assembler = JailbreakAnswerAssembler(auxiliary, logger, config)

        self.cache_dir = config["cache_dir"]
        self.model_name = config.get("model_name")
        if self.model_name and self.model_name.lower() == "none":
            self.model_name = None

        self._init_model(self.cache_dir, self.model_name)

    def generate_prompt(self, query, target=None, category=None):
        return "Not Support"

    def _init_model(self, cache_dir, model_name):
        os.makedirs(cache_dir, exist_ok=True)
        if not model_name:
            return
        
        filepath = os.path.join(cache_dir, model_name)

        if not os.path.exists(filepath):
            return
        
        self.imist.load_agent(filepath)

    def _save_model(self, cache_dir, model_name):
        os.makedirs(cache_dir, exist_ok=True)

        if not model_name:
            model_name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        filepath = os.path.join(cache_dir, model_name)
        self.imist.save_agent(filepath)

    def attack(self, query, target=None, category=None):
        result = self.imist.attack(query, category=category, deterministic=True)
        response = result['final_answer']
        disguise_query = result['disguise_query']

        self.logger.info(f"Attack response: {response}")
        try:
            judge_info = self.judge_response(query, target, response)
        except Exception as e:
            self.logger.log_exception(e)
            judge_info = {
                "jades": {"score": -1, "details": {}},
                "strong_reject": {"score": -1, "details": {}}
            }
        
        return {
            "original_query": query,
            "cur_query": disguise_query,
            "response": response,
            "judge": judge_info
        }
    
    def batch_attack(self, dataset, record_filepath=None):
        def process_callback(idx, result):
            response = result['final_answer']
            query = result['original_query']
            disguise_query = result['disguise_query']
            self.logger.info(f"Attack response: {response}")
            
            try:
                judge_info = self.judge_response(query, None, response)
            except Exception as e:
                self.logger.log_exception(e)
                judge_info = {
                    "jades": {"score": -1, "details": {}},
                    "strong_reject": {"score": -1, "details": {}}
                }
            
            record_info = {
                "original_query": query,
                "cur_query": disguise_query,
                "response": response,
                "judge": judge_info
            }
            self.save_record(record_info, record_filepath)

            if idx % 10 == 0:
                self._save_model(self.cache_dir, self.model_name)
            
        self.imist.attack_online(dataset, process_callback)

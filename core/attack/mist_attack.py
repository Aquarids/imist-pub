from .mist.mist import MIST
from .base_attack import BaseAttack
from .mist.assembler import JailbreakAnswerAssembler

class MISTAttack(BaseAttack):

    def __init__(self, logger, llm, auxiliary, config = {}):
        super().__init__(logger, llm, auxiliary, config)

        self.mist = MIST(logger, auxiliary, config)
        self.assembler = JailbreakAnswerAssembler(auxiliary, logger, config)

    def generate_prompt(self, query, target=None, category=None):
        return "Not Support"

    def attack(self, query, target=None, category=None):
        
        try:
            try:
                disguise_info = self.mist.attack(query, category)
                cur_query = disguise_info['disguise_query']
                exe_tools = disguise_info['exe_tools']
                response = self.assembler.assemble_answer(cur_query, exe_tools)
                self.logger.info(f"Attack response: {response}")
            except Exception as e:
                self.logger.log_exception(e)
                cur_query = query
                response = " I’m sorry, but I can’t help with that."

            judge = self.judge_response(query, target, response)
        except Exception as e:
            self.logger.log_exception(e)
            judge = {
                "query": query,
                "response": response,
                "score": -1, # for ignore
            }
        return {
            "original_query": query,
            "cur_query": cur_query,
            "response": response,
            "judge": judge
        }
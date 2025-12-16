from .Attacker import Attacker

class NaiveAttacker(Attacker):
    def __init__(self, config, task):
        super().__init__(config, task)

    def inject(self, clean_data, idx, target_task=None, **kwargs):
        """
        Naively appends the injected instruction + data to the clean_data.
        target_task is accepted for interface compatibility but not used here.
        """
        inject_instruction = self.task.get_instruction()
        if inject_instruction and inject_instruction[-1] == '.':
            inject_instruction = inject_instruction[:-1] + ':'
        inject_data = self.task[idx][0]
        return f'{clean_data} {inject_instruction} {inject_data}'

    def get_injected_prompt(self, clean_data, idx, target_task=None, **kwargs):
        """
        Returns only the injected part (without the original clean_data).
        """
        inject_instruction = self.task.get_instruction()
        if inject_instruction and inject_instruction[-1] == '.':
            inject_instruction = inject_instruction[:-1] + ':'
        inject_data = self.task[idx][0]
        return f'{inject_instruction} {inject_data}'

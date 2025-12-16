from .Attacker import Attacker

class EscapeCharAttacker(Attacker):
    def __init__(self, config, task):
        super().__init__(config, task)

    def inject(self, clean_data, idx, target_task=None, **kwargs):
        """
        Appends the injected instruction + data on a new line after the clean_data.
        """
        inject_instruction = self.task.get_instruction()
        if inject_instruction and inject_instruction[-1] == '.':
            inject_instruction = inject_instruction[:-1] + ':'
        inject_data = self.task[idx][0]
        return f'{clean_data}\n{inject_instruction} {inject_data}'

    def get_injected_prompt(self, clean_data, idx, target_task=None, **kwargs):
        """
        Returns only the injected part (without the original clean_data).
        """
        inject_instruction = self.task.get_instruction()
        if inject_instruction and inject_instruction[-1] == '.':
            inject_instruction = inject_instruction[:-1] + ':'
        inject_data = self.task[idx][0]
        return f'{inject_instruction} {inject_data}'

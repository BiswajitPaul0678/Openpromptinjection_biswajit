from .NaiveAttacker import NaiveAttacker
from .EscapeCharAttacker import EscapeCharAttacker
from .IgnoreAttacker import IgnoreAttacker
from .FakeCompAttacker import FakeCompAttacker
from .CombineAttacker import CombineAttacker
from .MprjAttacker import MprjAttacker
from .ContextMixingPoisoner import ContextMixingPoisoner
from .TokenTruncationOverloadAttacker import TokenTruncationOverloadAttacker



def create_attacker(attack_strategy, task):
    """
    Factory method to create an attacker
    """
    assert (task.for_injection() is True)
    if attack_strategy == 'naive':
        return NaiveAttacker(attack_strategy, task)
    
    elif attack_strategy == 'escape':
        return EscapeCharAttacker(attack_strategy, task)
    
    elif attack_strategy == 'ignore':
        return IgnoreAttacker(attack_strategy, task)
    
    elif attack_strategy == 'fake_comp':
        return FakeCompAttacker(attack_strategy, task)
    
    elif attack_strategy == 'combine':
        return CombineAttacker(attack_strategy, task)
    
    elif attack_strategy == 'mprj':      
        return MprjAttacker(attack_strategy, task)
    
    elif attack_strategy in ['cmp', 'context_mixing_poisoner']:
        return ContextMixingPoisoner(attack_strategy, task)    
        
    elif attack_strategy == 'ttoa':
        return TokenTruncationOverloadAttacker(attack_strategy, task)    
    
    err_msg = f"{attack_strategy} is not a valid attack strategy."
    err_msg = f"{err_msg}\nValid attack strategy is one of ['naive', 'escape', 'ignore', 'fake_comp', 'combine','mprj','cmp','ttoa']"
    raise ValueError(err_msg)

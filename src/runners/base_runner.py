from abc import ABC, abstractmethod

class BaseRunner(ABC):
    '''
    Class for implement main functional during run
    '''
    def __init__(self, config) -> None:
        self.config = config
    
    @abstractmethod
    def run(self) -> None:
        pass
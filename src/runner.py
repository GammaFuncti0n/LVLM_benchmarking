import logging
logger = logging.getLogger(__name__)

class Runner():
    def __init__(self, config)->None:
        self.config = config

    def run(self):
        print('Hi')
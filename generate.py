import yaml
import logging
from src.runners import GenerateRunner
from src import setup_logging, set_seed

setup_logging()
logger = logging.getLogger(__name__)

def main() -> None:
    with open('configs/generate.yaml', 'r') as f:
        config = yaml.safe_load(f)
    logger.info(config)

    #set_seed(config['env']['seed'])
    #logger.info("Set seed: %d", config['env']['seed'])

    runner = GenerateRunner(config)
    runner.run()

if __name__=='__main__':
    main()
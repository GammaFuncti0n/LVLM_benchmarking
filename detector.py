import yaml
import logging
from src.runners import DetectorRunner
from src import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

def main() -> None:
    with open('configs/detector.yaml', 'r') as f:
        config = yaml.safe_load(f)
    logger.info(config)

    runner = DetectorRunner(config)
    runner.run()

if __name__=='__main__':
    main()
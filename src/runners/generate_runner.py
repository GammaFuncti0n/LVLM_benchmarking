import torch
import os
import pandas as pd
from tqdm import tqdm
from PIL import Image
from src.runners import BaseRunner
from src.models import Qwen3_5

import logging
logger = logging.getLogger(__name__)

class GenerateRunner(BaseRunner):
    def __init__(self, config) -> None:
        self.config = config

        self.table_file = self.config['paths']['table_file']
        self.images_path = self.config['paths']['images_path']
        self.result_path = self.config['paths']['result_path']

        self.result_file = os.path.join(self.result_path)
        os.makedirs(self.result_file, exist_ok=True)
    
    def run(self) -> None:
        model = Qwen3_5(self.config)
        model._initmodel()

        df = pd.read_csv(self.table_file)
        df = df[['filename','question','answer']]
        df.dropna(inplace=True)
        df = df.reset_index(drop=True)

        logger.info(f'{df.shape=}')

        df_result = pd.DataFrame({})
        for i in tqdm(range(len(df))):
            file_name = df.loc[i, 'filename']
            question = df.loc[i, 'question']
            answer = df.loc[i, 'answer']
            try:
                img = Image.open(os.path.join(self.images_path, file_name))
            except:
                logger.info(f'Can not open image {i}: {file_name}')
                img = None
            
            if img:
                model_out = model.call_model(question, img)
            else:
                model_out = None

            df_atomic = pd.DataFrame({'filename': [file_name], 'question': [question], 'answer': [answer], 'model_answer': [model_out]})

            try:
                self.result_file = os.path.join(self.result_path, model.normalized_model_name)+'.csv'
                df_result = pd.read_csv(self.result_file)
            except FileNotFoundError:
                df_result = pd.DataFrame(columns = ['filename', 'question', 'answer', 'model_answer'])
            
            df_result = pd.concat([df_result, df_atomic])
            df_result.to_csv(self.result_file, index=False)
            logger.info(f'Save {i}: {model_out[:50]}')
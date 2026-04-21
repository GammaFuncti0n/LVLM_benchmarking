import torch
import os
import pandas as pd
import re
from tqdm import tqdm
import json
from PIL import Image
from src.runners import BaseRunner
from src.models import Qwen3_5

import logging
logger = logging.getLogger(__name__)

class DetectorRunner(BaseRunner):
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
        logger.info(f'{df.shape=}')

        required_keys = {'is_hallucination', 'confidence', 'reasoning'}

        for i in tqdm(range(len(df))):
            file_name = df.loc[i, 'filename']
            question = df.loc[i, 'question']
            answer = df.loc[i, 'answer']
            model_answer = df.loc[i, 'model_answer']
            try:
                img = Image.open(os.path.join(self.images_path, file_name))
            except:
                logger.info(f'Can not open image {i}: {file_name}')
                img = None
            
            if img:
                user_prompt = f'Question: {question}\n Model answer: {model_answer}'
                model_out = model.call_model(user_prompt, img)
                model_out = normalize_str(model_out)
            else:
                model_out = None 
            
            try:
                res_dict = json.loads(model_out)
            except:
                logger.info(f"Can not parse: {model_out}")
                res_dict = {"is_hallucination": None, "confidence": None, "reasoning": model_out}
            
            missing_keys = required_keys - res_dict.keys()
            for miss_key in missing_keys:
                logger.info(f'Missing key: {miss_key}')
                res_dict[miss_key] = None
            
            df_atomic = pd.DataFrame({'filename': [file_name], 'question': [question], 'answer': [answer], 'model_answer': [model_answer], 'is_hallucination': [res_dict['is_hallucination']], 'confidence': [res_dict['confidence']], 'reasoning': [res_dict['reasoning']]})

            try:
                self.result_file = os.path.join(self.result_path, f'detector_{model.normalized_model_name}')+'.csv'
                df_result = pd.read_csv(self.result_file)
            except FileNotFoundError:
                df_result = pd.DataFrame(columns = ['filename', 'question', 'answer', 'model_answer', 'is_hallucination', 'confidence', 'reasoning'])
            
            df_result = pd.concat([df_result, df_atomic])
            df_result.to_csv(self.result_file, index=False)
            logger.info(f'Save {i}: {model_out[:50] if model_out else None}')

def fix_apostrophe(s: str) -> str:
    key = '"reasoning": "'
    
    start = s.find(key)
    if start == -1:
        return s
    
    start += len(key)
    
    end = s.rfind('"}')
    if end == -1:
        raise ValueError("Cannot find JSON end")
    
    reasoning_raw = s[start:end]
    
    reasoning_fixed = reasoning_raw.replace('"', '\\"')
    
    fixed = s[:start] + reasoning_fixed + s[end:]
    return fixed

def fix_escape(s):
    return re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', s)

def normalize_str(s):
    s = s.replace('```json','').replace('```','').replace('\n','')
    s_1 = s.replace(' ','')
    if s_1[-2:] != '"}':
        s += '"}'
        logger.info('Error with missing \"}')
    elif s_1[-1] == '"':
        s += '}'
        logger.info('Error with missing }')
    s = fix_escape(s)
    s = fix_apostrophe(s)
    return s
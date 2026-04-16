from transformers import AutoProcessor, AutoModelForImageTextToText
import torch
import os
import re
from time import time
from PIL import Image
from src.prompts import system_prompt_generate

import logging
logger = logging.getLogger(__name__)

class Qwen3_5():
    '''
    Class for Qwen family models
    '''
    def __init__(self, config) -> None:
        self.config = config

        self.model_params = self.config['model']
        self.model_name = self.model_params['name']
        self.cache_path = self.model_params['cache_path']
        self.device = self.config['env']['device']
        self.max_new_tokens = self.model_params['generate_params']['max_new_tokens']
        self.temperature = self.model_params['generate_params']['temperature']

        self.normalized_model_name = re.sub(r'[\W]', '_', self.model_name, flags=re.UNICODE)

    def _initmodel(self) -> None:
        '''Initialize model'''
        try:
            hf_token = os.environ.get("HF_TOKEN")
            logger.info('Load HF token from env')
        except:
            hf_token = None
            logger.info('Set HF token as None')
        
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_name,
            token=hf_token,
            dtype=torch.bfloat16,
            device_map=self.device,
            cache_dir=self.cache_path
        )
        self.model.eval()

        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            cache_dir=self.cache_path
            )
        if self.processor.tokenizer.pad_token_id is None:
            self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id
        self.model.generation_config.pad_token_id = self.processor.tokenizer.pad_token_id

        logger.info(f'Succesfully load model: {self.model_name} to {self.cache_path}')

    def call_model(self, question: str, img: Image) -> str:
        messages = [
            {
                "role": "system",
                "content": system_prompt_generate()
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": question}
                ]
            }
        ]

        text = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False
        )

        inputs = self.processor(
            text=[text],
            images=[img],
            return_tensors="pt"
        ).to(self.model.device)

        with torch.inference_mode():
            if self.temperature <= 0.0:
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False
                )
            else:
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature
                )

        out_text = self.processor.decode(out[0], skip_special_tokens=True)
        out_text = out_text.split('</think>')[-1].strip()

        return out_text
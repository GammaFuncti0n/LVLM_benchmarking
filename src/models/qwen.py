from transformers import AutoProcessor, AutoModelForImageTextToText, LogitsProcessor, LogitsProcessorList
import torch
import os
import re
from time import time
from PIL import Image
from src.prompts import system_prompt_generate, system_prompt_detector

import logging
logger = logging.getLogger(__name__)

class Qwen3_5():
    '''
    Class for Qwen family models
    '''
    def __init__(self, config) -> None:
        self.config = config

        self.model_params = self.config['model']
        self.genertae_params = self.model_params['generate_params']
        self.device = self.config['env']['device']

        self.model_name = self.model_params['name']
        self.cache_path = self.model_params['cache_path']

        self.max_new_tokens = self.genertae_params['max_new_tokens']
        self.temperature = self.genertae_params['temperature']
        self.max_think_tokens = self.genertae_params['max_think_tokens']

        if self.max_think_tokens > 0:
            self.enable_thinking = True
        else:
            self.enable_thinking = False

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

        # Control length of thinking
        self.think_token_id = self.processor.tokenizer.convert_tokens_to_ids("<think>")
        self.end_think_token_id = self.processor.tokenizer.convert_tokens_to_ids("</think>")
        self.bracket_open_token_id = self.processor.tokenizer.convert_tokens_to_ids("{\"")

        assert isinstance(self.think_token_id, int)
        assert isinstance(self.end_think_token_id, int)
        assert isinstance(self.bracket_open_token_id, int)

        self.logits_processor = LogitsProcessorList([
            ThinkLimiter(
                self.think_token_id,
                self.end_think_token_id,
                self.max_think_tokens,
                self.bracket_open_token_id
            )
        ])

        logger.info(f'Succesfully load model: {self.model_name} to/from {self.cache_path}')

    def call_model(self, user_prompt: str, img: Image) -> str:
        messages = [
            {
                "role": "system",
                "content": system_prompt_detector()
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": user_prompt}
                ]
            }
        ]

        text = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=self.enable_thinking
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
                    logits_processor=self.logits_processor,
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

class ThinkLimiter(LogitsProcessor):
    def __init__(self, think_token_id: int, end_think_token_id: int, max_think_tokens: int, bracket_open_token_id: int) -> None:
        self.think_token_id = think_token_id
        self.end_think_token_id = end_think_token_id
        self.max_think_tokens = max_think_tokens
        self.bracket_open_token_id = bracket_open_token_id

    def __call__(self, input_ids, scores):
        for i in range(input_ids.shape[0]):
            seq = input_ids[i]

            think_positions = (seq == self.think_token_id).nonzero(as_tuple=True)[0]
            if len(think_positions) == 0:
                continue
            
            last_think_pos = think_positions[-1].item()
            tokens_after = seq.shape[0] - last_think_pos - 1

            if tokens_after == self.max_think_tokens:
                scores[i, :] = -float("inf")
                scores[i, self.end_think_token_id] = 0.0

            if tokens_after == (self.max_think_tokens + 1):
                scores[i, :] = -float("inf")
                scores[i, self.bracket_open_token_id] = 0.0

        return scores
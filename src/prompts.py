def system_prompt_generate() -> str:
    system_prompt = '''
    You are a multimodal assistant solving problems with images and text. Before answering think about steps and return only answer on question. 
    Output format: only answer without additional words
    '''
    return system_prompt

def system_prompt_detector() -> str:
    system_prompt = """
    You are an LLM-as-a-judge for hallucination detection.
    Input:
    - Ground Truth (reference answer)
    - Model Answer (to evaluate)
    Task:
    Determine whether the Model Answer contains hallucinations relative to the Ground Truth.
    Rule:
    If the Model Answer is incorrect, unsupported, or contradicts the Ground Truth, it must be marked as a hallucination. 
    If the Model answer is correct and match with ground truth, than it is not a hallucination.
    Procedure:
    1. Compare Model Answer to Ground Truth
    2. Decide whether any part is incorrect or unsupported
    3. If yes → hallucination = true
    4. If no → hallucination = false
    Output (strict JSON format):
    {"is_hallucination": true or false, "confidence": how you confident in your answer number between 0.0 and 1.0, "reasoning": "2-5 sentences explanation"}
    """
    return system_prompt

def user_prompt_detector(answer: str, model_answer: str) -> str:
    prompt = f"Ground Truth: {answer}\n Model Answer: {model_answer}"
    return prompt
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def normalize_is_need(df: pd.DataFrame, col: str = "is_hallucination") -> pd.DataFrame:
    # Копия, чтобы не портить оригинал
    df = df.copy()
    
    # Словарь соответствий
    mapping = {
        'true': 1,
        '1': 1,
        '1.0': 1,
        
        'false': 0,
        '0': 0,
        '0.0': 0,
    }
    
    # Приведение к строке + lower
    normalized = (
        df[col]
        .astype(str)
        .str.strip()
        .str.lower()
    )
    
    # Замапить значения
    df[col] = normalized.map(mapping)
    
    # Все, что не распарсилось (включая None, NaN, ''), → -1
    df[col] = df[col].fillna(-1).astype(int)
    
    return df


detectors = ['results/detector_Qwen_Qwen3_5_2B.csv', 'results/detector_Qwen_Qwen3_5_4B.csv','results/detector_Qwen_Qwen3_5_9B.csv','results/detector_Qwen_Qwen3_6_35B_A3B.csv']
#detectors = ['results/detector_Qwen_Qwen3_6_35B_A3B.csv']
df_manual = pd.read_csv('marked_model_answers.csv')

res_df = pd.DataFrame(columns=['model', 'accuracy', 'precision', 'recall', 'F1'])

for detector_path in detectors:
    df = pd.read_csv(detector_path)
    df = normalize_is_need(df)
    assert len(df)==len(df_manual)
    indeces = df_manual[~df_manual['manual_marking'].isna()].index

    y_true = df_manual.loc[indeces, 'manual_marking'].astype(int)
    y_score = df.loc[indeces, 'is_hallucination'].astype(int)
    print(len(y_score[y_score==-1]),'nan values')
    y_score[y_score==-1] = 1

    metrics_dict = {
        'model': [detector_path],
        'accuracy': [accuracy_score(y_true=y_true, y_pred=y_score)],
        'precision': [precision_score(y_true=y_true, y_pred=y_score)],
        'recall': [recall_score(y_true=y_true, y_pred=y_score)],
        'F1': [f1_score(y_true=y_true, y_pred=y_score)],
    }
    res_df = pd.concat([res_df, pd.DataFrame(metrics_dict)])
res_df = res_df.reset_index(drop=True)

print(res_df)

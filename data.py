import pandas as pd
import numpy as np
from typing import Tuple, Optional

def generate_ar1_data(phi: float, sigma: float, n_points: int = 100, seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)
    y = np.zeros(n_points)
    epsilon = np.random.normal(0, sigma, n_points)
    
    y[0] = epsilon[0]
    
    for t in range(1, n_points):
        y[t] = phi * y[t-1] + epsilon[t]
        
    df = pd.DataFrame({
        'timestamp': range(n_points),
        'value': y
    })
    return df

def prepare_lagged_data(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    values = df['value'].values
    y = values[1:]
    X = values[:-1]
    
    return X, y

def validate_csv(df: pd.DataFrame) -> Tuple[bool, Optional[str]]:
    if 'value' not in df.columns:
        if len(df.columns) == 1:
            df.columns = ['value']
        elif 'Value' in df.columns:
            df.rename(columns={'Value': 'value'}, inplace=True)
        else:
            return False, "CSV must contain a 'value' column."
            
    if not pd.api.types.is_numeric_dtype(df['value']):
        return False, "The 'value' column must be numeric."
        
    if 'timestamp' not in df.columns:
        df['timestamp'] = range(len(df))
        
    return True, None

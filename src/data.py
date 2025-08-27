from __future__ import annotations
from pathlib import Path
from typing import List, Optional, Tuple
import pandas as pd
from sklearn.datasets import fetch_20newsgroups

# Load 20 Newsgroups (train/test already split) and return two DataFrames
# with columns: text, label, label_id

def load_20newsgroups(categories: Optional[List[str]] = None) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    train = fetch_20newsgroups(subset="train", categories=categories, shuffle=True, random_state=42,
                               remove=("headers", "footers", "quotes"))
    test = fetch_20newsgroups(subset="test", categories=categories, shuffle=True, random_state=42,
                              remove=("headers", "footers", "quotes"))

    target_names = list(train.target_names)
    df_train = pd.DataFrame({
        "text": train.data,
        "label_id": train.target,
        "label": [target_names[i] for i in train.target],
    })
    df_test = pd.DataFrame({
        "text": test.data,
        "label_id": test.target,
        "label": [target_names[i] for i in test.target],
    })
    return df_train, df_test, target_names
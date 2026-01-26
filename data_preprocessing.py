import pandas as pd

def load_dataset(fake_path,true_path):
    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    fake_df['label']= 1
    true_df['label']= 0

    df = pd.concat([fake_df,true_df], axis=0)
    df = df[["text","label"]].dropna()

    return df

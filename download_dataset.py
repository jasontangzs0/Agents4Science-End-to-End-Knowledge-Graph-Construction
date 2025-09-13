import pandas as pd

splits = {'train': 'train.json', 'test': 'test.json'}
df = pd.read_json("hf://datasets/llamafactory/fiqa/" + splits["train"])

print(df.head())
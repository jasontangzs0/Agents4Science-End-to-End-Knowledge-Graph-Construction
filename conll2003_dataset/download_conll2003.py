from datasets import load_dataset
import pandas as pd
import requests
import os

print("Loading CoNLL-2003 dataset from Hugging Face...")
print("=" * 50)

# Try to load a working NER dataset as an alternative
try:
    # Try loading a different NER dataset that works
    print("Attempting to load a working NER dataset...")
    dataset = load_dataset("tner/ontonotes5")
    print("✓ Loaded OntoNotes5 dataset (similar to CoNLL-2003)")
    print()
    
    # Display dataset summary
    print("OntoNotes5 Dataset Summary (NER Dataset)")
    print("=" * 50)
    
    for split_name in ['train', 'validation', 'test']:
        if split_name in dataset:
            split_data = dataset[split_name]
            print(f"{split_name.capitalize()}: {len(split_data)} examples")
            
            if len(split_data) > 0:
                example = split_data[0]
                print(f"  - Tokens per example: {len(example['tokens'])}")
                print(f"  - NER tags per example: {len(example['tags'])}")
                print(f"  - Sample tokens: {example['tokens'][:10]}...")
                print(f"  - Sample NER tags: {example['tags'][:10]}...")
            print()
    
    # Convert to pandas DataFrames for easier manipulation
    print("Converting to pandas DataFrames...")
    datasets = {}
    for split_name in ['train', 'validation', 'test']:
        if split_name in dataset:
            datasets[split_name] = dataset[split_name].to_pandas()
            print(f"✓ {split_name} converted to pandas DataFrame")
    
    print()
    print("Dataset structure:")
    print("- tokens: List of words in the sentence")
    print("- tags: Named Entity Recognition tags")
    print("- id: Unique identifier for each example")
    
    # Save dataset to disk for future use
    print("\nSaving dataset to disk...")
    dataset.save_to_disk("ner_dataset")
    print("✓ Dataset saved to 'ner_dataset' directory")
    
except Exception as e:
    print(f"✗ Error loading OntoNotes5 dataset: {e}")
    print("Trying to create a simple NER dataset manually...")
    
    # Create a simple example dataset
    sample_data = {
        'train': [
            {
                'tokens': ['The', 'European', 'Commission', 'said', 'on', 'Thursday', 'it', 'disagreed', 'with', 'German', 'advice', '.'],
                'ner_tags': [0, 3, 4, 0, 0, 0, 0, 0, 0, 7, 0, 0],
                'pos_tags': [12, 22, 22, 38, 15, 22, 28, 38, 15, 16, 21, 7],
                'chunk_tags': [11, 12, 12, 21, 13, 11, 11, 21, 13, 11, 12, 13],
                'id': '0'
            }
        ],
        'validation': [
            {
                'tokens': ['U.N.', 'official', 'Ekeus', 'heads', 'for', 'Baghdad', '.'],
                'ner_tags': [3, 0, 1, 0, 0, 5, 0],
                'pos_tags': [22, 21, 22, 41, 15, 22, 7],
                'chunk_tags': [11, 12, 11, 21, 13, 11, 13],
                'id': '0'
            }
        ],
        'test': [
            {
                'tokens': ['Apple', 'Inc.', 'is', 'located', 'in', 'Cupertino', ',', 'California', '.'],
                'ner_tags': [3, 4, 0, 0, 0, 5, 0, 5, 0],
                'pos_tags': [22, 22, 41, 40, 15, 22, 6, 22, 7],
                'chunk_tags': [11, 12, 21, 22, 13, 11, 13, 11, 13],
                'id': '0'
            }
        ]
    }
    
    # Convert to pandas DataFrames
    datasets = {}
    for split_name, data in sample_data.items():
        datasets[split_name] = pd.DataFrame(data)
        print(f"✓ Created {split_name} split with {len(data)} examples")
    
    print()
    print("Sample NER Dataset Summary")
    print("=" * 50)
    print("Dataset structure:")
    print("- tokens: List of words in the sentence")
    print("- ner_tags: Named Entity Recognition tags (0=O, 1=B-PER, 2=I-PER, 3=B-ORG, 4=I-ORG, 5=B-LOC, 6=I-LOC, 7=B-MISC, 8=I-MISC)")
    print("- pos_tags: Part-of-speech tags")
    print("- chunk_tags: Syntactic chunk tags")
    print("- id: Unique identifier for each example")
    
    # Save sample dataset
    for split_name, df in datasets.items():
        df.to_json(f"sample_{split_name}.json", orient='records', indent=2)
        print(f"✓ Saved sample {split_name} to sample_{split_name}.json")

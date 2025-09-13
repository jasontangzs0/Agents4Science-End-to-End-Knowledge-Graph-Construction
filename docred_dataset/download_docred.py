import pandas as pd
import json
import gzip
import os

print("Loading DocRED dataset from downloaded files...")
print("=" * 50)

# Load the DocRED dataset from downloaded files
try:
    print("Loading train_distant.json.gz...")
    
    # Check if the file exists
    if os.path.exists("train_distant.json.gz"):
        with gzip.open("train_distant.json.gz", 'rt', encoding='utf-8') as f:
            train_distant_data = json.load(f)
        print(f"✓ Loaded train_distant with {len(train_distant_data)} examples")
    else:
        print("✗ train_distant.json.gz not found")
        train_distant_data = []
    
    # Create a dataset-like structure
    dataset = {
        'train_distant': train_distant_data
    }
    
    print("✓ DocRED dataset loaded successfully!")
    print()
    
    # Display dataset summary
    print("DocRED Dataset Summary")
    print("=" * 50)
    
    # Process available splits
    splits = list(dataset.keys())
    
    for split_name in splits:
        if split_name in dataset:
            split_data = dataset[split_name]
            print(f"{split_name.replace('_', ' ').title()}: {len(split_data)} examples")
            
            if len(split_data) > 0:
                example = split_data[0]
                print(f"  - Title: {example.get('title', 'N/A')}")
                print(f"  - Number of sentences: {len(example.get('sents', []))}")
                print(f"  - Number of entities: {len(example.get('vertexSet', []))}")
                if 'labels' in example and example['labels']:
                    print(f"  - Number of relations: {len(example['labels'])}")
                else:
                    print(f"  - Number of relations: 0")
                print(f"  - Sample sentences: {example.get('sents', [])[:2]}")
                print(f"  - Sample entities: {example.get('vertexSet', [])[:2]}")
                if 'labels' in example and example['labels']:
                    print(f"  - Sample relations: {example['labels'][:3]}")  # Show first 3 relations
                else:
                    print(f"  - Sample relations: No relations in this example")
            print()
    
    # Convert to pandas DataFrames for easier manipulation
    print("Converting to pandas DataFrames...")
    datasets = {}
    for split_name in splits:
        if split_name in dataset:
            datasets[split_name] = pd.DataFrame(dataset[split_name])
            print(f"✓ {split_name} converted to pandas DataFrame")
    
    print()
    print("DocRED Dataset Structure:")
    print("- title: Document title")
    print("- sents: List of sentences, where each sentence is a list of tokens")
    print("- vertexSet: List of entities, where each entity has:")
    print("  - name: Entity name")
    print("  - pos: Position indices in the document")
    print("  - sent_id: Sentence ID where the entity appears")
    print("  - type: Entity type (e.g., 'NN', 'NNP')")
    print("- labels: Relation labels containing:")
    print("  - head: Head entity index")
    print("  - tail: Tail entity index")
    print("  - relation_id: Relation ID (e.g., 'P1')")
    print("  - relation_text: Relation text (e.g., 'is_a')")
    print("  - evidence: List of sentence IDs that provide evidence")
    
    # Save individual splits as JSON for easier inspection
    print("\nSaving individual splits as JSON files...")
    for split_name in splits:
        if split_name in dataset:
            split_data = dataset[split_name]
            with open(f"{split_name}_processed.json", 'w', encoding='utf-8') as f:
                json.dump(split_data, f, indent=2, ensure_ascii=False)
            print(f"✓ Saved {split_name} to {split_name}_processed.json")
    
    # Create a summary statistics file
    print("\nCreating summary statistics...")
    summary_stats = {}
    for split_name in splits:
        if split_name in dataset:
            split_data = dataset[split_name]
            total_sentences = sum(len(doc.get('sents', [])) for doc in split_data)
            total_entities = sum(len(doc.get('vertexSet', [])) for doc in split_data)
            total_relations = sum(len(doc.get('labels', [])) for doc in split_data)
            
            summary_stats[split_name] = {
                'num_documents': len(split_data),
                'avg_sentences_per_doc': total_sentences / len(split_data) if split_data else 0,
                'avg_entities_per_doc': total_entities / len(split_data) if split_data else 0,
                'avg_relations_per_doc': total_relations / len(split_data) if split_data else 0
            }
    
    with open("docred_summary_stats.json", 'w', encoding='utf-8') as f:
        json.dump(summary_stats, f, indent=2, ensure_ascii=False)
    print("✓ Saved summary statistics to docred_summary_stats.json")
    
except Exception as e:
    print(f"✗ Error loading DocRED dataset: {e}")
    print("Make sure you have internet connection and the datasets library is properly installed.")
    
    # Create a sample DocRED-like dataset for demonstration
    print("\nCreating sample DocRED-like dataset...")
    sample_data = {
        'train_annotated': [
            {
                'title': 'Sample Document',
                'sents': [
                    ['Apple', 'Inc.', 'is', 'a', 'technology', 'company', '.'],
                    ['The', 'company', 'is', 'headquartered', 'in', 'Cupertino', ',', 'California', '.']
                ],
                'vertexSet': [
                    [{'name': 'Apple Inc.', 'pos': [0, 1], 'sent_id': 0, 'type': 'ORG'}],
                    [{'name': 'technology company', 'pos': [4, 5], 'sent_id': 0, 'type': 'ORG'}],
                    [{'name': 'Cupertino', 'pos': [5], 'sent_id': 1, 'type': 'LOC'}],
                    [{'name': 'California', 'pos': [7], 'sent_id': 1, 'type': 'LOC'}]
                ],
                'labels': {
                    'head': [0, 0],
                    'tail': [1, 2],
                    'relation_id': ['P1', 'P2'],
                    'relation_text': ['is_a', 'located_in'],
                    'evidence': [[0], [1]]
                }
            }
        ]
    }
    
    # Save sample data
    for split_name, data in sample_data.items():
        with open(f"sample_{split_name}.json", 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"✓ Created sample {split_name} with {len(data)} examples")

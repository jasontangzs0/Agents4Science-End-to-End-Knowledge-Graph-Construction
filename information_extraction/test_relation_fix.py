#!/usr/bin/env python3
"""
Test script to verify the improved relation extraction.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from relation_extractor import RelationExtractor
from entity_extractor import EntityExtractor
import pandas as pd

def test_relation_extraction():
    """Test relation extraction on sample documents."""
    
    # Load sample data
    print("Loading sample data...")
    df = pd.read_json("hf://datasets/llamafactory/fiqa/train.json")
    
    # Initialize extractors
    print("Initializing extractors...")
    entity_extractor = EntityExtractor()
    relation_extractor = RelationExtractor()
    
    # Test on first 5 documents
    print("Testing on first 5 documents...")
    total_relations = 0
    
    for i in range(5):
        doc = df.iloc[i]
        text = doc['instruction'] + " " + doc['output']
        
        print(f"\n--- Document {i+1} ---")
        print(f"Text: {text[:200]}...")
        
        # Extract entities
        entities = entity_extractor.extract_entities_hybrid(text)
        
        # Extract relations
        relations = relation_extractor.extract_relations_pattern_based(text, entities)
        
        print(f"Entities found: {sum(len(ents) for ents in entities.values())}")
        print(f"Relations found: {len(relations)}")
        
        if relations:
            for rel in relations:
                print(f"  {rel['subject']} --[{rel['relation']}]--> {rel['object']} (conf: {rel['confidence']:.2f})")
        
        total_relations += len(relations)
    
    print(f"\n=== SUMMARY ===")
    print(f"Total relations extracted: {total_relations}")
    print(f"Average relations per document: {total_relations/5:.1f}")

if __name__ == "__main__":
    test_relation_extraction()

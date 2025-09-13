#!/usr/bin/env python3
"""
CDR Dataset Processing Script.
Processes the BioCreative V Chemical Disease Relation (CDR) dataset.
"""

import pandas as pd
import json
import os
import re
from typing import Dict, List, Set, Any

def parse_pubtator_file(file_path: str) -> List[Dict]:
    """
    Parse PubTator format file and extract documents with annotations.
    
    Args:
        file_path: Path to the PubTator file
        
    Returns:
        List of documents with text and annotations
    """
    documents = []
    current_doc = None
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                if current_doc:
                    documents.append(current_doc)
                    current_doc = None
                continue
                
            # Check if line uses | separator (title/abstract) or tab separator (entities/relations)
            if '|' in line:
                parts = line.split('|')
                if len(parts) == 3 and parts[1] in ['t', 'a']:
                    # Title or abstract
                    doc_id = parts[0]
                    text_type = parts[1]  # 't' for title, 'a' for abstract
                    text = parts[2]
                    
                    if current_doc is None or current_doc['doc_id'] != doc_id:
                        if current_doc:
                            documents.append(current_doc)
                        current_doc = {
                            'doc_id': doc_id,
                            'title': '',
                            'abstract': '',
                            'entities': [],
                            'relations': []
                        }
                    
                    if text_type == 't':
                        current_doc['title'] = text
                    elif text_type == 'a':
                        current_doc['abstract'] = text
            else:
                parts = line.split('\t')
                if len(parts) == 6:
                    # Entity annotation: doc_id, start, end, text, type, id
                    if current_doc and current_doc['doc_id'] == parts[0]:
                        entity = {
                            'start': int(parts[1]),
                            'end': int(parts[2]),
                            'text': parts[3],
                            'type': parts[4],
                            'id': parts[5]
                        }
                        current_doc['entities'].append(entity)
                elif len(parts) == 4 and parts[1] == 'CID':
                    # Chemical-Disease relation: doc_id, CID, chemical_id, disease_id
                    if current_doc and current_doc['doc_id'] == parts[0]:
                        relation = {
                            'type': 'chemical_disease_relation',
                            'chemical_id': parts[2],
                            'disease_id': parts[3]
                        }
                        current_doc['relations'].append(relation)
    
    # Add the last document
    if current_doc:
        documents.append(current_doc)
    
    return documents

def process_cdr_dataset():
    """
    Process the CDR dataset and create a structured format.
    """
    print("🧬 Processing CDR Dataset...")
    print("=" * 50)
    
    # Define file paths
    base_path = "CDR_Data/CDR.Corpus.v010516"
    files = {
        'train': f"{base_path}/CDR_TrainingSet.PubTator.txt",
        'dev': f"{base_path}/CDR_DevelopmentSet.PubTator.txt",
        'test': f"{base_path}/CDR_TestSet.PubTator.txt"
    }
    
    all_documents = []
    dataset_stats = {}
    
    for split, file_path in files.items():
        if os.path.exists(file_path):
            print(f"📚 Processing {split} set: {file_path}")
            documents = parse_pubtator_file(file_path)
            all_documents.extend(documents)
            
            # Calculate statistics
            total_entities = sum(len(doc['entities']) for doc in documents)
            total_relations = sum(len(doc['relations']) for doc in documents)
            
            # Count entity types
            entity_types = {}
            for doc in documents:
                for entity in doc['entities']:
                    entity_type = entity['type']
                    entity_types[entity_type] = entity_types.get(entity_type, 0) + 1
            
            dataset_stats[split] = {
                'documents': len(documents),
                'entities': total_entities,
                'relations': total_relations,
                'entity_types': entity_types
            }
            
            print(f"✓ {split}: {len(documents)} documents, {total_entities} entities, {total_relations} relations")
        else:
            print(f"✗ File not found: {file_path}")
    
    # Save processed data
    print(f"\n💾 Saving processed data...")
    
    # Save all documents
    with open('cdr_processed.json', 'w', encoding='utf-8') as f:
        json.dump(all_documents, f, indent=2, ensure_ascii=False)
    
    # Save statistics
    with open('cdr_summary_stats.json', 'w', encoding='utf-8') as f:
        json.dump(dataset_stats, f, indent=2, ensure_ascii=False)
    
    # Print overall statistics
    print("\n📊 CDR Dataset Summary:")
    print("=" * 50)
    
    total_docs = len(all_documents)
    total_entities = sum(len(doc['entities']) for doc in all_documents)
    total_relations = sum(len(doc['relations']) for doc in all_documents)
    
    print(f"📚 Total Documents: {total_docs}")
    print(f"🏷️  Total Entities: {total_entities}")
    print(f"🔗 Total Relations: {total_relations}")
    
    # Count overall entity types
    all_entity_types = {}
    for doc in all_documents:
        for entity in doc['entities']:
            entity_type = entity['type']
            all_entity_types[entity_type] = all_entity_types.get(entity_type, 0) + 1
    
    print(f"\n🏷️  Entity Types:")
    for entity_type, count in sorted(all_entity_types.items()):
        print(f"   • {entity_type}: {count}")
    
    # Sample document
    if all_documents:
        print(f"\n📄 Sample Document:")
        sample_doc = all_documents[0]
        print(f"   ID: {sample_doc['doc_id']}")
        print(f"   Title: {sample_doc['title'][:100]}...")
        print(f"   Abstract: {sample_doc['abstract'][:200]}...")
        print(f"   Entities: {len(sample_doc['entities'])}")
        print(f"   Relations: {len(sample_doc['relations'])}")
    
    print(f"\n✅ CDR dataset processing completed!")
    print(f"📁 Files created:")
    print(f"   • cdr_processed.json - Processed documents")
    print(f"   • cdr_summary_stats.json - Dataset statistics")

def main():
    """Main function to process CDR dataset."""
    try:
        process_cdr_dataset()
    except Exception as e:
        print(f"✗ Error processing CDR dataset: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

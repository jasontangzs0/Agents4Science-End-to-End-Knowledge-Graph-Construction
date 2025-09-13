#!/usr/bin/env python3
"""
Run Information Extraction on the FULL FiQA dataset.
Optimized for processing all 5,000+ documents efficiently.
"""

import pandas as pd
import json
import os
import time
import gc
from typing import Dict, List, Any
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ie_config import get_config
from entity_extractor import EntityExtractor
from relation_extractor import RelationExtractor

class FullDatasetIE:
    """
    Information Extraction for the full FiQA dataset with memory optimization.
    """
    
    def __init__(self, ontology_path: str = "../financial_ontology.json"):
        """Initialize the full dataset IE system."""
        self.config = get_config()
        self.ontology_path = ontology_path
        
        # Initialize extractors
        self.entity_extractor = EntityExtractor(ontology_path)
        self.relation_extractor = RelationExtractor(ontology_path)
        
        # Results storage
        self.all_entities = []
        self.all_relations = []
        self.processed_count = 0
        
    def load_full_dataset(self):
        """Load the complete FiQA dataset."""
        try:
            print("📚 Loading FULL FiQA dataset...")
            df = pd.read_json("hf://datasets/llamafactory/fiqa/train.json")
            
            print(f"✓ Dataset loaded: {len(df)} documents")
            return df
            
        except Exception as e:
            print(f"✗ Dataset loading failed: {e}")
            return None
    
    def process_documents_in_chunks(self, df: pd.DataFrame):
        """Process documents in memory-efficient chunks."""
        chunk_size = self.config['processing']['batch_size']
        total_docs = len(df)
        
        print(f"🚀 Starting IE on {total_docs} documents in chunks of {chunk_size}")
        print("=" * 60)
        
        start_time = time.time()
        
        for chunk_start in range(0, total_docs, chunk_size):
            chunk_end = min(chunk_start + chunk_size, total_docs)
            chunk_df = df.iloc[chunk_start:chunk_end]
            
            # Process chunk
            self._process_chunk(chunk_df, chunk_start, total_docs)
            
            # Memory management
            gc.collect()
            
            # Progress reporting
            progress_pct = (chunk_end / total_docs) * 100
            elapsed_time = time.time() - start_time
            estimated_total = elapsed_time / (chunk_end / total_docs)
            remaining_time = estimated_total - elapsed_time
            
            print(f"📊 Progress: {progress_pct:.1f}% ({chunk_end}/{total_docs}) - "
                  f"Elapsed: {elapsed_time/60:.1f}min - "
                  f"Remaining: {remaining_time/60:.1f}min")
            
            # Save checkpoint
            if self.config['output']['save_checkpoints'] and chunk_end % self.config['output']['checkpoint_interval'] == 0:
                self._save_checkpoint(chunk_end)
    
    def _process_chunk(self, chunk_df: pd.DataFrame, chunk_start: int, total_docs: int):
        """Process a chunk of documents."""
        # Prepare documents
        documents = []
        for _, row in chunk_df.iterrows():
            text = f"{row['instruction']} {row['output']}"
            documents.append(text)
        
        # Entity extraction
        entity_results = self.entity_extractor.extract_entities_from_batch(documents)
        
        # Relation extraction
        relation_results = self.relation_extractor.extract_relations_from_batch(documents, entity_results)
        
        # Store results
        for i, (entity_result, relation_result) in enumerate(zip(entity_results, relation_results)):
            # Add document index
            entity_result['document_index'] = chunk_start + i
            relation_result['document_index'] = chunk_start + i
            
            self.all_entities.append(entity_result)
            self.all_relations.append(relation_result)
        
        self.processed_count += len(documents)
    
    def _save_checkpoint(self, processed_count: int):
        """Save checkpoint to resume processing later."""
        try:
            checkpoint_data = {
                'processed_count': processed_count,
                'entities': self.all_entities,
                'relations': self.all_relations,
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            }
            
            checkpoint_file = f"{self.config['output']['checkpoint_prefix']}{processed_count}.json"
            with open(checkpoint_file, 'w', encoding='utf-8') as f:
                json.dump(checkpoint_data, f, indent=2, ensure_ascii=False)
            
            print(f"💾 Checkpoint saved: {checkpoint_file}")
            
        except Exception as e:
            print(f"✗ Checkpoint save failed: {e}")
    
    def save_final_results(self):
        """Save the final IE results."""
        try:
            # Compile final results
            final_results = {
                'entities': self.all_entities,
                'relations': self.all_relations,
                'metadata': {
                    'total_documents': self.processed_count,
                    'total_entities': sum(r['entity_count'] for r in self.all_entities),
                    'total_relations': sum(r['relation_count'] for r in self.all_relations),
                    'extraction_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                    'extraction_method': 'hybrid_rule_based_llm_full_dataset',
                    'ontology_path': self.ontology_path
                }
            }
            
            # Save entities
            entities_file = self.config['output']['entities_filename']
            with open(entities_file, 'w', encoding='utf-8') as f:
                json.dump(self.all_entities, f, indent=2, ensure_ascii=False)
            
            # Save relations
            relations_file = self.config['output']['relations_filename']
            with open(relations_file, 'w', encoding='utf-8') as f:
                json.dump(self.all_relations, f, indent=2, ensure_ascii=False)
            
            # Save combined results
            combined_file = self.config['output']['ie_results_filename']
            with open(combined_file, 'w', encoding='utf-8') as f:
                json.dump(final_results, f, indent=2, ensure_ascii=False)
            
            print(f"💾 Final results saved:")
            print(f"   - Entities: {entities_file}")
            print(f"   - Relations: {relations_file}")
            print(f"   - Combined: {combined_file}")
            
            return True
            
        except Exception as e:
            print(f"✗ Final save failed: {e}")
            return False
    
    def print_final_summary(self):
        """Print final summary of IE results."""
        print("\n📋 Full Dataset IE Summary")
        print("=" * 50)
        
        total_entities = sum(r['entity_count'] for r in self.all_entities)
        total_relations = sum(r['relation_count'] for r in self.all_relations)
        
        print(f"📊 Statistics:")
        print(f"   - Documents Processed: {self.processed_count}")
        print(f"   - Total Entities: {total_entities}")
        print(f"   - Total Relations: {total_relations}")
        print(f"   - Average Entities per Doc: {total_entities/self.processed_count:.1f}")
        print(f"   - Average Relations per Doc: {total_relations/self.processed_count:.1f}")
        
        # Entity type distribution
        entity_types = {}
        for doc_result in self.all_entities:
            for concept_type, entities in doc_result['entities'].items():
                entity_types[concept_type] = entity_types.get(concept_type, 0) + len(entities)
        
        print(f"\n🏷️  Top Entity Types:")
        for entity_type, count in sorted(entity_types.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"   {entity_type}: {count} entities")
        
        # Relation type distribution
        relation_types = {}
        for doc_result in self.all_relations:
            for relation in doc_result['relations']:
                rel_type = relation['relation']
                relation_types[rel_type] = relation_types.get(rel_type, 0) + 1
        
        print(f"\n🔗 Top Relation Types:")
        for relation_type, count in sorted(relation_types.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"   {relation_type}: {count} relations")
    
    def run_full_ie(self):
        """Run IE on the complete dataset."""
        print("🎯 Full Dataset Information Extraction")
        print("=" * 60)
        
        # Load dataset
        df = self.load_full_dataset()
        if df is None:
            return False
        
        # Process in chunks
        self.process_documents_in_chunks(df)
        
        # Save results
        if self.save_final_results():
            self.print_final_summary()
            print("\n🎉 Full dataset IE completed successfully!")
            print("📋 Ready for Stage 3: Entity Resolution (ER)")
            return True
        else:
            print("\n❌ Full dataset IE failed!")
            return False


def main():
    """Main function to run full dataset IE."""
    print("🚀 Full Dataset Information Extraction")
    print("=" * 60)
    
    # Load configuration
    config = get_config()
    
    # Print configuration
    print(f"📊 Configuration:")
    print(f"   - Batch size: {config['processing']['batch_size']}")
    print(f"   - Checkpoint interval: {config['output']['checkpoint_interval']}")
    print(f"   - Save checkpoints: {config['output']['save_checkpoints']}")
    print()
    
    # Initialize and run
    ie_system = FullDatasetIE()
    success = ie_system.run_full_ie()
    
    if success:
        print("\n🎉 Full dataset Information Extraction completed!")
        print("📁 Check the output files for extracted entities and relations")
    else:
        print("\n❌ Full dataset Information Extraction failed!")


if __name__ == "__main__":
    main()

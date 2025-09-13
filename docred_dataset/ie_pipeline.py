#!/usr/bin/env python3
"""
Information Extraction (IE) Pipeline for DocRED Dataset.
Extracts entities and relations from document-level data using general knowledge patterns.
"""

import pandas as pd
import json
import os
import time
from typing import Dict, List, Set, Any, Tuple
from collections import defaultdict
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ie_config import get_config
from entity_extractor import DocREDEntityExtractor
from relation_extractor import DocREDRelationExtractor

class DocREDIEPipeline:
    """
    Complete Information Extraction pipeline for DocRED dataset.
    """
    
    def __init__(self, ontology_path: str = "general_ontology.json"):
        """
        Initialize the IE pipeline.
        
        Args:
            ontology_path: Path to the ontology file
        """
        self.config = get_config()
        self.ontology_path = ontology_path
        
        # Initialize extractors
        self.entity_extractor = DocREDEntityExtractor(ontology_path)
        self.relation_extractor = DocREDRelationExtractor(ontology_path)
        
        # Results storage
        self.extracted_entities = []
        self.extracted_relations = []
        self.corpus = []
        
    def load_corpus(self, sample_size: int = None, sampling_strategy: str = None):
        """
        Load DocRED dataset as corpus for IE.
        
        Args:
            sample_size: Number of documents to sample (from config if None, None = all)
            sampling_strategy: Sampling strategy (from config if None)
        """
        sample_size = sample_size or self.config['sampling']['sample_size']
        sampling_strategy = sampling_strategy or self.config['sampling']['sampling_strategy']
        
        try:
            if sample_size is None or sampling_strategy == "full":
                print(f"Loading FULL DocRED dataset (all documents)...")
            else:
                print(f"Loading DocRED dataset (sample size: {sample_size}, strategy: {sampling_strategy})...")
            
            # Load processed DocRED data
            with open("train_distant_processed.json", 'r', encoding='utf-8') as f:
                all_data = json.load(f)
            
            # Apply sampling strategy
            if sample_size and sample_size < len(all_data):
                if sampling_strategy == "random":
                    import random
                    self.corpus = random.sample(all_data, sample_size)
                elif sampling_strategy == "diverse":
                    # Take every nth document for diversity
                    step = len(all_data) // sample_size
                    self.corpus = all_data[::step][:sample_size]
                else:
                    # Default: take first N documents
                    self.corpus = all_data[:sample_size]
            else:
                self.corpus = all_data
            
            print(f"✓ Loaded {len(self.corpus)} documents for IE")
            
        except Exception as e:
            print(f"✗ Error loading DocRED dataset: {e}")
            self.corpus = []
    
    def extract_entities_from_corpus(self):
        """Extract entities from the entire corpus."""
        print("\n🔍 Extracting entities from corpus...")
        print("=" * 50)
        
        batch_size = self.config['processing']['batch_size']
        progress_interval = self.config['processing']['progress_interval']
        
        for i, document in enumerate(self.corpus):
            try:
                # Extract entities from document
                entities = self.entity_extractor.extract_entities_from_document(document)
                self.extracted_entities.extend(entities)
                
                # Progress reporting
                if (i + 1) % progress_interval == 0:
                    print(f"   Processed {i + 1}/{len(self.corpus)} documents ({len(self.extracted_entities)} entities)")
                
                # Batch processing delay
                if (i + 1) % batch_size == 0:
                    time.sleep(self.config['processing']['batch_delay'])
                    
            except Exception as e:
                print(f"✗ Error processing document {i}: {e}")
                continue
        
        print(f"✓ Entity extraction completed: {len(self.extracted_entities)} entities extracted")
    
    def extract_relations_from_corpus(self):
        """Extract relations from the entire corpus."""
        print("\n🔗 Extracting relations from corpus...")
        print("=" * 50)
        
        batch_size = self.config['processing']['batch_size']
        progress_interval = self.config['processing']['progress_interval']
        
        for i, document in enumerate(self.corpus):
            try:
                # Get entities for this document
                doc_entities = [e for e in self.extracted_entities 
                              if e.get('document_id') == document.get('title', 'unknown')]
                
                # Extract relations from document
                relations = self.relation_extractor.extract_relations_from_document(document, doc_entities)
                self.extracted_relations.extend(relations)
                
                # Progress reporting
                if (i + 1) % progress_interval == 0:
                    print(f"   Processed {i + 1}/{len(self.corpus)} documents ({len(self.extracted_relations)} relations)")
                
                # Batch processing delay
                if (i + 1) % batch_size == 0:
                    time.sleep(self.config['processing']['batch_delay'])
                    
            except Exception as e:
                print(f"✗ Error processing document {i}: {e}")
                continue
        
        print(f"✓ Relation extraction completed: {len(self.extracted_relations)} relations extracted")
    
    def save_results(self):
        """Save extraction results to files."""
        print("\n💾 Saving extraction results...")
        
        # Save entities
        entities_file = self.config['output']['entities_filename']
        with open(entities_file, 'w', encoding='utf-8') as f:
            json.dump(self.extracted_entities, f, indent=2, ensure_ascii=False)
        print(f"✓ Saved {len(self.extracted_entities)} entities to {entities_file}")
        
        # Save relations
        relations_file = self.config['output']['relations_filename']
        with open(relations_file, 'w', encoding='utf-8') as f:
            json.dump(self.extracted_relations, f, indent=2, ensure_ascii=False)
        print(f"✓ Saved {len(self.extracted_relations)} relations to {relations_file}")
        
        # Save combined results
        ie_results = {
            "entities": self.extracted_entities,
            "relations": self.extracted_relations,
            "statistics": self.get_statistics()
        }
        
        results_file = self.config['output']['ie_results_filename']
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(ie_results, f, indent=2, ensure_ascii=False)
        print(f"✓ Saved combined results to {results_file}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the extraction results."""
        # Entity statistics
        entity_types = defaultdict(int)
        for entity in self.extracted_entities:
            entity_types[entity['type']] += 1
        
        # Relation statistics
        relation_types = defaultdict(int)
        for relation in self.extracted_relations:
            relation_types[relation['relation']] += 1
        
        # Document statistics
        documents_with_entities = len(set(e.get('document_id', '') for e in self.extracted_entities))
        documents_with_relations = len(set(r.get('document_id', '') for r in self.extracted_relations))
        
        return {
            "total_entities": len(self.extracted_entities),
            "total_relations": len(self.extracted_relations),
            "entity_types": dict(entity_types),
            "relation_types": dict(relation_types),
            "documents_processed": len(self.corpus),
            "documents_with_entities": documents_with_entities,
            "documents_with_relations": documents_with_relations,
            "avg_entities_per_doc": len(self.extracted_entities) / len(self.corpus) if self.corpus else 0,
            "avg_relations_per_doc": len(self.extracted_relations) / len(self.corpus) if self.corpus else 0
        }
    
    def print_statistics(self):
        """Print extraction statistics."""
        stats = self.get_statistics()
        
        print("\n" + "=" * 50)
        print("📊 EXTRACTION STATISTICS")
        print("=" * 50)
        
        print(f"\n📄 Documents: {stats['documents_processed']}")
        print(f"   • With entities: {stats['documents_with_entities']}")
        print(f"   • With relations: {stats['documents_with_relations']}")
        
        print(f"\n🎯 Entities: {stats['total_entities']}")
        print(f"   • Average per document: {stats['avg_entities_per_doc']:.2f}")
        print("   • By type:")
        for entity_type, count in sorted(stats['entity_types'].items()):
            print(f"     - {entity_type}: {count}")
        
        print(f"\n🔗 Relations: {stats['total_relations']}")
        print(f"   • Average per document: {stats['avg_relations_per_doc']:.2f}")
        print("   • By type:")
        for relation_type, count in sorted(stats['relation_types'].items()):
            print(f"     - {relation_type}: {count}")
        
        print("\n" + "=" * 50)
    
    def run_full_pipeline(self, sample_size: int = None):
        """
        Run the complete IE pipeline.
        
        Args:
            sample_size: Number of documents to process (None for all)
        """
        print("🚀 Starting DocRED Information Extraction Pipeline")
        print("=" * 60)
        
        start_time = time.time()
        
        # Step 1: Load corpus
        self.load_corpus(sample_size)
        if not self.corpus:
            print("✗ No corpus loaded. Exiting.")
            return
        
        # Step 2: Extract entities
        self.extract_entities_from_corpus()
        
        # Step 3: Extract relations
        self.extract_relations_from_corpus()
        
        # Step 4: Save results
        self.save_results()
        
        # Step 5: Print statistics
        self.print_statistics()
        
        end_time = time.time()
        print(f"\n⏱️ Total processing time: {end_time - start_time:.2f} seconds")
        print("✅ DocRED IE Pipeline completed successfully!")

def main():
    """Main function to run the IE pipeline."""
    print("🧠 DocRED Information Extraction Pipeline")
    print("=" * 60)
    
    # Initialize pipeline
    pipeline = DocREDIEPipeline()
    
    # Run pipeline on sample (100 documents for testing)
    pipeline.run_full_pipeline(sample_size=100)
    
    print("\n🎉 Pipeline execution completed!")

if __name__ == "__main__":
    main()

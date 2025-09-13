#!/usr/bin/env python3
"""
Information Extraction Pipeline for CDR Dataset.
Orchestrates the complete IE process for biomedical knowledge extraction.
"""

import json
import os
import sys
import time
from typing import Dict, List, Set, Any
import random

from entity_extractor import CDREntityExtractor
from relation_extractor import CDRRelationExtractor
from ie_config import get_config

class CDRIEPipeline:
    """
    Main pipeline for CDR information extraction.
    """
    
    def __init__(self, config: Dict = None):
        """
        Initialize the IE pipeline.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or get_config()
        self.entity_extractor = CDREntityExtractor(self.config)
        self.relation_extractor = CDRRelationExtractor(self.config)
        self.output_config = self.config['output']
        
    def load_cdr_data(self, data_path: str = "cdr_processed.json") -> List[Dict]:
        """
        Load CDR dataset.
        
        Args:
            data_path: Path to the processed CDR data
            
        Returns:
            List of documents
        """
        try:
            print(f"📚 Loading CDR data from {data_path}...")
            
            with open(data_path, 'r', encoding='utf-8') as f:
                documents = json.load(f)
            
            print(f"✓ Loaded {len(documents)} documents")
            return documents
            
        except Exception as e:
            print(f"✗ Error loading CDR data: {e}")
            return []
    
    def sample_documents(self, documents: List[Dict], sample_size: int = None) -> List[Dict]:
        """
        Sample documents for processing.
        
        Args:
            documents: List of all documents
            sample_size: Number of documents to sample
            
        Returns:
            List of sampled documents
        """
        if sample_size is None or sample_size >= len(documents):
            return documents
        
        print(f"📊 Sampling {sample_size} documents from {len(documents)} total...")
        sampled_docs = random.sample(documents, sample_size)
        print(f"✓ Sampled {len(sampled_docs)} documents")
        
        return sampled_docs
    
    def extract_entities(self, documents: List[Dict]) -> List[Dict]:
        """
        Extract entities from documents.
        
        Args:
            documents: List of documents to process
            
        Returns:
            List of extracted entities
        """
        print("\n🔍 Starting Entity Extraction...")
        print("=" * 50)
        
        start_time = time.time()
        entities = self.entity_extractor.process_documents(documents)
        end_time = time.time()
        
        print(f"✓ Entity extraction completed in {end_time - start_time:.2f} seconds")
        print(f"   Total entities extracted: {len(entities)}")
        
        # Count entities by type
        entity_types = {}
        for entity in entities:
            entity_type = entity['type']
            entity_types[entity_type] = entity_types.get(entity_type, 0) + 1
        
        print(f"   Entity types:")
        for entity_type, count in sorted(entity_types.items()):
            print(f"     • {entity_type}: {count}")
        
        return entities
    
    def extract_relations(self, documents: List[Dict], entities: List[Dict]) -> List[Dict]:
        """
        Extract relations from documents.
        
        Args:
            documents: List of documents to process
            entities: List of extracted entities
            
        Returns:
            List of extracted relations
        """
        print("\n🔗 Starting Relation Extraction...")
        print("=" * 50)
        
        start_time = time.time()
        relations = self.relation_extractor.process_documents(documents, entities)
        end_time = time.time()
        
        print(f"✓ Relation extraction completed in {end_time - start_time:.2f} seconds")
        print(f"   Total relations extracted: {len(relations)}")
        
        # Count relations by type
        relation_types = {}
        for relation in relations:
            relation_type = relation['relation']
            relation_types[relation_type] = relation_types.get(relation_type, 0) + 1
        
        print(f"   Relation types:")
        for relation_type, count in sorted(relation_types.items()):
            print(f"     • {relation_type}: {count}")
        
        return relations
    
    def save_results(self, entities: List[Dict], relations: List[Dict], documents: List[Dict]):
        """
        Save extraction results to files.
        
        Args:
            entities: List of extracted entities
            relations: List of extracted relations
            documents: List of processed documents
        """
        print("\n💾 Saving Results...")
        print("=" * 50)
        
        # Save entities
        entities_file = self.output_config['entities_filename']
        try:
            with open(entities_file, 'w', encoding='utf-8') as f:
                json.dump(entities, f, indent=2, ensure_ascii=False)
            print(f"✓ Entities saved to {entities_file}")
        except Exception as e:
            print(f"✗ Error saving entities: {e}")
        
        # Save relations
        relations_file = self.output_config['relations_filename']
        try:
            with open(relations_file, 'w', encoding='utf-8') as f:
                json.dump(relations, f, indent=2, ensure_ascii=False)
            print(f"✓ Relations saved to {relations_file}")
        except Exception as e:
            print(f"✗ Error saving relations: {e}")
        
        # Save combined results
        results_file = self.output_config['ie_results_filename']
        try:
            results = {
                'metadata': {
                    'dataset': 'CDR',
                    'extraction_date': time.strftime('%Y-%m-%d %H:%M:%S'),
                    'total_documents': len(documents),
                    'total_entities': len(entities),
                    'total_relations': len(relations),
                    'config': self.config
                },
                'statistics': {
                    'entity_types': self._count_entity_types(entities),
                    'relation_types': self._count_relation_types(relations),
                    'extraction_methods': self._count_extraction_methods(entities, relations)
                },
                'entities': entities,
                'relations': relations
            }
            
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"✓ Combined results saved to {results_file}")
        except Exception as e:
            print(f"✗ Error saving combined results: {e}")
    
    def _count_entity_types(self, entities: List[Dict]) -> Dict[str, int]:
        """Count entities by type."""
        entity_types = {}
        for entity in entities:
            entity_type = entity['type']
            entity_types[entity_type] = entity_types.get(entity_type, 0) + 1
        return entity_types
    
    def _count_relation_types(self, relations: List[Dict]) -> Dict[str, int]:
        """Count relations by type."""
        relation_types = {}
        for relation in relations:
            relation_type = relation['relation']
            relation_types[relation_type] = relation_types.get(relation_type, 0) + 1
        return relation_types
    
    def _count_extraction_methods(self, entities: List[Dict], relations: List[Dict]) -> Dict[str, int]:
        """Count extraction methods used."""
        methods = {}
        
        for entity in entities:
            method = entity.get('extraction_method', 'unknown')
            methods[f"entity_{method}"] = methods.get(f"entity_{method}", 0) + 1
        
        for relation in relations:
            method = relation.get('extraction_method', 'unknown')
            methods[f"relation_{method}"] = methods.get(f"relation_{method}", 0) + 1
        
        return methods
    
    def run_pipeline(self, data_path: str = "cdr_processed.json", sample_size: int = None):
        """
        Run the complete IE pipeline.
        
        Args:
            data_path: Path to the CDR data
            sample_size: Number of documents to process (None for all)
        """
        print("🚀 CDR Information Extraction Pipeline")
        print("=" * 50)
        
        start_time = time.time()
        
        # Load data
        documents = self.load_cdr_data(data_path)
        if not documents:
            print("✗ No documents loaded. Exiting.")
            return
        
        # Sample documents if specified
        if sample_size:
            documents = self.sample_documents(documents, sample_size)
        
        # Extract entities
        entities = self.extract_entities(documents)
        
        # Extract relations
        relations = self.extract_relations(documents, entities)
        
        # Save results
        self.save_results(entities, relations, documents)
        
        end_time = time.time()
        
        # Print final summary
        print("\n" + "=" * 50)
        print("📊 PIPELINE SUMMARY")
        print("=" * 50)
        print(f"⏱️  Total processing time: {end_time - start_time:.2f} seconds")
        print(f"📚 Documents processed: {len(documents)}")
        print(f"🏷️  Entities extracted: {len(entities)}")
        print(f"🔗 Relations extracted: {len(relations)}")
        print(f"📁 Results saved to:")
        print(f"   • {self.output_config['entities_filename']}")
        print(f"   • {self.output_config['relations_filename']}")
        print(f"   • {self.output_config['ie_results_filename']}")
        
        print("\n✅ CDR Information Extraction Pipeline completed!")

def main():
    """Main function to run the IE pipeline."""
    # Initialize pipeline
    pipeline = CDRIEPipeline()
    
    # Run pipeline
    pipeline.run_pipeline(sample_size=100)  # Process 100 documents for testing

if __name__ == "__main__":
    main()

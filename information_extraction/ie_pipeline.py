#!/usr/bin/env python3
"""
Information Extraction (IE) Pipeline for Knowledge Graph Construction.
Stage 2: Extract entities and relations from corpus using the ontology.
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
from entity_extractor import EntityExtractor
from relation_extractor import RelationExtractor

class IEPipeline:
    """
    Complete Information Extraction pipeline using efficient hybrid approach.
    """
    
    def __init__(self, ontology_path: str = "../financial_ontology.json"):
        """
        Initialize the IE pipeline.
        
        Args:
            ontology_path: Path to the ontology file
        """
        self.config = get_config()
        self.ontology_path = ontology_path
        
        # Initialize extractors
        self.entity_extractor = EntityExtractor(ontology_path)
        self.relation_extractor = RelationExtractor(ontology_path)
        
        # Results storage
        self.extracted_entities = []
        self.extracted_relations = []
        self.corpus = []
        
    def load_corpus(self, sample_size: int = None, sampling_strategy: str = None):
        """
        Load FiQA dataset as corpus for IE.
        
        Args:
            sample_size: Number of documents to sample (from config if None, None = all)
            sampling_strategy: Sampling strategy (from config if None)
        """
        sample_size = sample_size or self.config['sampling']['sample_size']
        sampling_strategy = sampling_strategy or self.config['sampling']['sampling_strategy']
        
        try:
            if sample_size is None or sampling_strategy == "full":
                print(f"Loading FULL FiQA dataset (all documents)...")
            else:
                print(f"Loading FiQA dataset (sample size: {sample_size}, strategy: {sampling_strategy})...")
            
            df = pd.read_json("hf://datasets/llamafactory/fiqa/train.json")
            
            # Combine instruction and output
            documents = []
            for _, row in df.iterrows():
                text = f"{row['instruction']} {row['output']}"
                documents.append(text)
            
            # Apply sampling strategy
            if sample_size is None or sampling_strategy == "full":
                # Use all documents
                self.corpus = documents
                print(f"✓ Loaded FULL dataset: {len(self.corpus)} documents")
            elif len(documents) > sample_size:
                if sampling_strategy == "random":
                    import random
                    self.corpus = random.sample(documents, sample_size)
                elif sampling_strategy == "diverse":
                    self.corpus = self._diverse_sampling(documents, sample_size)
                elif sampling_strategy == "representative":
                    self.corpus = self._representative_sampling(documents, sample_size)
                else:
                    import random
                    self.corpus = random.sample(documents, sample_size)
                print(f"✓ Loaded {len(self.corpus)} documents (sampled from {len(documents)})")
            else:
                self.corpus = documents
                print(f"✓ Loaded {len(self.corpus)} documents")
            
            return True
            
        except Exception as e:
            print(f"✗ Corpus loading failed: {e}")
            return False
    
    def _diverse_sampling(self, documents: List[str], sample_size: int) -> List[str]:
        """Sample documents to maximize diversity."""
        import random
        from collections import defaultdict
        
        sampled = []
        length_buckets = defaultdict(list)
        
        # Group by length buckets
        for doc in documents:
            length_bucket = len(doc) // 500  # 500 char buckets
            length_buckets[length_bucket].append(doc)
        
        # Sample from each bucket
        for bucket_docs in length_buckets.values():
            if len(sampled) < sample_size:
                sampled.append(random.choice(bucket_docs))
        
        # Fill remaining slots randomly
        while len(sampled) < sample_size and len(sampled) < len(documents):
            doc = random.choice(documents)
            if doc not in sampled:
                sampled.append(doc)
        
        return sampled
    
    def _representative_sampling(self, documents: List[str], sample_size: int) -> List[str]:
        """Sample documents to be representative of the corpus."""
        import random
        
        # Sort by length to get a range
        documents_sorted = sorted(documents, key=len)
        
        # Sample from different parts of the distribution
        sampled = []
        step = len(documents_sorted) // sample_size
        
        for i in range(sample_size):
            idx = min(i * step, len(documents_sorted) - 1)
            sampled.append(documents_sorted[idx])
        
        return sampled
    
    def run_entity_extraction(self):
        """Run entity extraction on the corpus."""
        print("🔍 Starting entity extraction...")
        
        batch_size = self.config['processing']['batch_size']
        progress_interval = self.config['processing']['progress_interval']
        all_entity_results = []
        
        total_batches = (len(self.corpus) - 1) // batch_size + 1
        
        # Process documents in batches
        for batch_idx in range(0, len(self.corpus), batch_size):
            batch = self.corpus[batch_idx:batch_idx + batch_size]
            batch_num = batch_idx // batch_size + 1
            
            # Progress reporting
            if batch_idx % (progress_interval * batch_size) == 0 or batch_num == total_batches:
                processed_docs = min(batch_idx + batch_size, len(self.corpus))
                progress_pct = (processed_docs / len(self.corpus)) * 100
                print(f"Processing entity extraction batch {batch_num}/{total_batches} ({len(batch)} documents) - Progress: {progress_pct:.1f}%")
            
            # Extract entities from batch
            batch_results = self.entity_extractor.extract_entities_from_batch(batch)
            all_entity_results.extend(batch_results)
            
            # Add delay to avoid rate limiting
            time.sleep(self.config['processing']['batch_delay'])
        
        self.extracted_entities = all_entity_results
        print(f"✓ Entity extraction completed: {len(all_entity_results)} documents processed")
        
        return all_entity_results
    
    def run_relation_extraction(self):
        """Run relation extraction on the corpus."""
        print("🔗 Starting relation extraction...")
        
        batch_size = self.config['processing']['batch_size']
        progress_interval = self.config['processing']['progress_interval']
        all_relation_results = []
        
        total_batches = (len(self.corpus) - 1) // batch_size + 1
        
        # Process documents in batches
        for batch_idx in range(0, len(self.corpus), batch_size):
            batch = self.corpus[batch_idx:batch_idx + batch_size]
            batch_entities = self.extracted_entities[batch_idx:batch_idx + batch_size]
            batch_num = batch_idx // batch_size + 1
            
            # Progress reporting
            if batch_idx % (progress_interval * batch_size) == 0 or batch_num == total_batches:
                processed_docs = min(batch_idx + batch_size, len(self.corpus))
                progress_pct = (processed_docs / len(self.corpus)) * 100
                print(f"Processing relation extraction batch {batch_num}/{total_batches} ({len(batch)} documents) - Progress: {progress_pct:.1f}%")
            
            # Extract relations from batch
            batch_results = self.relation_extractor.extract_relations_from_batch(batch, batch_entities)
            all_relation_results.extend(batch_results)
            
            # Add delay to avoid rate limiting
            time.sleep(self.config['processing']['batch_delay'])
        
        self.extracted_relations = all_relation_results
        print(f"✓ Relation extraction completed: {len(all_relation_results)} documents processed")
        
        return all_relation_results
    
    def run_full_extraction(self):
        """Run the complete IE pipeline."""
        print("🚀 Starting Information Extraction Pipeline")
        print("=" * 60)
        
        # Load corpus
        if not self.load_corpus():
            return None
        
        # Run entity extraction
        entity_results = self.run_entity_extraction()
        
        # Run relation extraction
        relation_results = self.run_relation_extraction()
        
        # Compile results
        ie_results = {
            'entities': entity_results,
            'relations': relation_results,
            'metadata': {
                'corpus_size': len(self.corpus),
                'total_entities': sum(r['entity_count'] for r in entity_results),
                'total_relations': sum(r['relation_count'] for r in relation_results),
                'extraction_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'extraction_method': 'hybrid_rule_based_llm',
                'batch_size': self.config['processing']['batch_size'],
                'ontology_path': self.ontology_path
            }
        }
        
        return ie_results
    
    def save_results(self, results: Dict[str, Any]):
        """Save IE results to files."""
        try:
            # Save entities
            entities_file = self.config['output']['entities_filename']
            with open(entities_file, 'w', encoding='utf-8') as f:
                json.dump(results['entities'], f, indent=2, ensure_ascii=False)
            
            # Save relations
            relations_file = self.config['output']['relations_filename']
            with open(relations_file, 'w', encoding='utf-8') as f:
                json.dump(results['relations'], f, indent=2, ensure_ascii=False)
            
            # Save combined results
            combined_file = self.config['output']['ie_results_filename']
            with open(combined_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            
            print(f"💾 IE results saved:")
            print(f"   - Entities: {entities_file}")
            print(f"   - Relations: {relations_file}")
            print(f"   - Combined: {combined_file}")
            
            return True
            
        except Exception as e:
            print(f"✗ Error saving results: {e}")
            return False
    
    def print_summary(self, results: Dict[str, Any]):
        """Print IE results summary."""
        print("\n📋 Information Extraction Summary")
        print("=" * 50)
        
        metadata = results['metadata']
        print(f"📊 Statistics:")
        print(f"   - Documents Processed: {metadata['corpus_size']}")
        print(f"   - Total Entities: {metadata['total_entities']}")
        print(f"   - Total Relations: {metadata['total_relations']}")
        print(f"   - Extraction Method: {metadata['extraction_method']}")
        print(f"   - Batch Size: {metadata['batch_size']}")
        
        # Entity type distribution
        entity_types = defaultdict(int)
        for doc_result in results['entities']:
            for concept_type, entities in doc_result['entities'].items():
                entity_types[concept_type] += len(entities)
        
        print(f"\n🏷️  Entity Type Distribution:")
        for entity_type, count in sorted(entity_types.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"   {entity_type}: {count} entities")
        
        # Relation type distribution
        relation_types = defaultdict(int)
        for doc_result in results['relations']:
            for relation in doc_result['relations']:
                relation_types[relation['relation']] += 1
        
        print(f"\n🔗 Relation Type Distribution:")
        for relation_type, count in sorted(relation_types.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"   {relation_type}: {count} relations")
        
        # Sample entities and relations
        print(f"\n📝 Sample Entities:")
        sample_entities = []
        for doc_result in results['entities'][:3]:
            for concept_type, entities in doc_result['entities'].items():
                sample_entities.extend(entities[:2])
        
        for entity in sample_entities[:5]:
            print(f"   {entity['text']} ({entity['concept_type']}, confidence: {entity['confidence']:.2f})")
        
        print(f"\n🔗 Sample Relations:")
        sample_relations = []
        for doc_result in results['relations'][:3]:
            sample_relations.extend(doc_result['relations'][:2])
        
        for relation in sample_relations[:5]:
            print(f"   {relation['subject']} --[{relation['relation']}]--> {relation['object']} (confidence: {relation['confidence']:.2f})")


def main():
    """Main function to run the IE pipeline."""
    print("🎯 Information Extraction Pipeline")
    print("=" * 50)
    
    # Load configuration
    config = get_config()
    
    # Print configuration
    if config['output']['verbose']:
        print(f"📊 Sample size: {config['sampling']['sample_size']}")
        print(f"📊 Sampling strategy: {config['sampling']['sampling_strategy']}")
        print(f"📊 Batch size: {config['processing']['batch_size']}")
        print()
    
    # Initialize IE pipeline
    pipeline = IEPipeline()
    
    # Run full extraction
    results = pipeline.run_full_extraction()
    
    if results:
        # Print summary
        pipeline.print_summary(results)
        
        # Save results
        if pipeline.save_results(results):
            print("\n🎉 Information extraction completed successfully!")
            print("📁 Check the output files for extracted entities and relations")
            print("📋 Ready for Stage 3: Entity Resolution (ER)")
        else:
            print("\n❌ Information extraction failed!")
    else:
        print("\n❌ Information extraction failed!")


if __name__ == "__main__":
    main()

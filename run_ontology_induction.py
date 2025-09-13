#!/usr/bin/env python3
"""
Complete Ontology Induction System
This script implements Stage 1 of the knowledge graph pipeline: LLM-driven ontology creation
"""

import pandas as pd
import json
import os
import time
from typing import Dict, List, Set, Any, Tuple
from collections import defaultdict
import re

# Import our LLM client and configuration
from openrouter_llm_interaction import OpenRouterLLM
from ontology_config import get_config

class FinancialOntologyExtractor:
    """
    Financial domain ontology extractor using LLM.
    """
    
    def __init__(self, config=None):
        self.llm = None
        self.concept_types = {}
        self.relation_types = set()
        self.config = config or get_config()
    
    def _extract_json_from_response(self, response):
        """Extract JSON from LLM response that might be wrapped in markdown."""
        # Try to find JSON in markdown code blocks
        import re
        
        # Look for JSON in code blocks
        json_match = re.search(r'```(?:json)?\s*(\[.*?\]|\{.*?\})\s*```', response, re.DOTALL)
        if json_match:
            return json_match.group(1).strip()
        
        # Look for JSON without code blocks
        json_match = re.search(r'(\[.*?\]|\{.*?\})', response, re.DOTALL)
        if json_match:
            return json_match.group(1).strip()
        
        return None
        
    def initialize(self):
        """Initialize the LLM client."""
        try:
            self.llm = OpenRouterLLM()
            print("✓ LLM client initialized")
            return True
        except Exception as e:
            print(f"✗ LLM initialization failed: {e}")
            return False
    
    def load_corpus(self, sample_size=10, sampling_strategy="random"):
        """
        Load FiQA dataset as corpus with intelligent sampling.
        
        Args:
            sample_size: Number of documents to sample
            sampling_strategy: "random", "diverse", or "representative"
        """
        try:
            print(f"Loading FiQA dataset (sample size: {sample_size}, strategy: {sampling_strategy})...")
            df = pd.read_json("hf://datasets/llamafactory/fiqa/train.json")
            
            # Combine instruction and output
            documents = []
            for _, row in df.iterrows():
                text = f"{row['instruction']} {row['output']}"
                documents.append(text)
            
            # Apply sampling strategy
            if len(documents) > sample_size:
                if sampling_strategy == "random":
                    import random
                    documents = random.sample(documents, sample_size)
                elif sampling_strategy == "diverse":
                    documents = self._diverse_sampling(documents, sample_size)
                elif sampling_strategy == "representative":
                    documents = self._representative_sampling(documents, sample_size)
                else:
                    import random
                    documents = random.sample(documents, sample_size)
            
            print(f"✓ Loaded {len(documents)} documents using {sampling_strategy} sampling")
            return documents
            
        except Exception as e:
            print(f"✗ Corpus loading failed: {e}")
            return []
    
    def _diverse_sampling(self, documents, sample_size):
        """Sample documents to maximize diversity."""
        import random
        from collections import defaultdict
        
        # Simple diversity based on text length and content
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
    
    def _representative_sampling(self, documents, sample_size):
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
    
    def extract_concepts_from_text(self, text):
        """Extract financial concepts from text using LLM."""
        system_prompt = """You are a financial ontology expert. Extract key financial concepts from the text.
        
        Focus on:
        - Financial entities (companies, stocks, bonds, funds, banks)
        - Financial concepts (interest rates, dividends, taxes, inflation)
        - Regulatory bodies (IRS, SEC, Federal Reserve)
        - Financial instruments (stocks, bonds, derivatives, ETFs)
        - Economic indicators (GDP, unemployment, inflation)
        
        Return as JSON list of strings. Be specific and avoid generic terms."""
        
        user_prompt = f"""Extract financial concepts from this text:

{text[:1500]}

Return as JSON list of strings."""
        
        try:
            response = self.llm.simple_chat(user_prompt, system_prompt)
            
            # Parse JSON response
            if response.strip().startswith('[') and response.strip().endswith(']'):
                concepts = json.loads(response.strip())
                return [c.strip() for c in concepts if c.strip()]
            else:
                # Fallback parsing
                concepts = re.findall(r'"([^"]+)"', response)
                return [c.strip() for c in concepts if c.strip()]
                
        except Exception as e:
            print(f"Error extracting concepts: {e}")
            return []
    
    def extract_relations_from_text(self, text, concepts):
        """Extract relations between concepts."""
        if len(concepts) < 2:
            return []
        
        system_prompt = """You are a relationship extraction expert. Find relationships between financial concepts.
        
        Common financial relationships:
        - owns, invests_in, manages, controls
        - regulates, governs, oversees, supervises
        - affects, influences, impacts, determines
        - pays, receives, distributes, collects
        - trades, exchanges, converts, sells
        - calculates, measures, determines, computes
        
        Return as JSON list of objects: [{"subject": "X", "relation": "Y", "object": "Z"}]"""
        
        user_prompt = f"""Given these concepts: {', '.join(concepts[:8])}

Find relationships between them in this text:

{text[:1500]}

Return as JSON list of relationship objects."""
        
        try:
            response = self.llm.simple_chat(user_prompt, system_prompt)
            
            if response.strip().startswith('[') and response.strip().endswith(']'):
                relations_data = json.loads(response.strip())
                relations = []
                for rel in relations_data:
                    if isinstance(rel, dict) and all(k in rel for k in ['subject', 'relation', 'object']):
                        relations.append((rel['subject'], rel['relation'], rel['object']))
                return relations
            else:
                return []
                
        except Exception as e:
            print(f"Error extracting relations: {e}")
            return []
    
    
    def run_extraction(self, documents, batch_size=3):
        """
        Run the complete ontology extraction process with batch processing.
        
        Args:
            documents: List of documents to process
            batch_size: Number of documents to process in each batch
        """
        print("🚀 Starting ontology extraction with batch processing...")
        
        all_concept_types = {}
        all_relation_types = set()
        
        # Process documents in batches to optimize LLM usage
        for batch_idx in range(0, len(documents), batch_size):
            batch = documents[batch_idx:batch_idx + batch_size]
            print(f"Processing batch {batch_idx//batch_size + 1}/{(len(documents)-1)//batch_size + 1} ({len(batch)} documents)")
            
            # Extract concept types from batch
            batch_concept_types = self.extract_concept_types_from_batch(batch)
            all_concept_types.update(batch_concept_types)
            
            # Extract relation types from batch
            batch_relation_types = self.extract_relation_types_from_batch(batch)
            all_relation_types.update(batch_relation_types)
            
            # Add delay to avoid rate limiting
            time.sleep(2)
        
        print(f"✓ Extracted {len(all_concept_types)} concept types and {len(all_relation_types)} relation types")
        
        # Create ontology (conceptual framework only)
        ontology = {
            'concepts': all_concept_types,
            'relations': list(all_relation_types),
            'metadata': {
                'corpus_size': len(documents),
                'concept_type_count': len(all_concept_types),
                'relation_type_count': len(all_relation_types),
                'extraction_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'extraction_method': 'LLM-based with OpenRouter (batch processing)',
                'batch_size': batch_size,
                'ontology_type': 'conceptual_framework'
            }
        }
        
        return ontology
    
    def extract_concept_types_from_batch(self, batch_documents):
        """Extract concept types (entity categories) from a batch of documents in one LLM call."""
        # Combine batch documents
        combined_text = "\n\n---DOCUMENT_SEPARATOR---\n\n".join(batch_documents)
        
        system_prompt = """You are a financial ontology expert. Identify the TYPES of financial concepts that exist in the domain.
        
        Focus on identifying CONCEPTUAL CATEGORIES, not specific instances. For example:
        - Instead of "Apple Inc." → "ORGANIZATION" 
        - Instead of "AAPL stock" → "FINANCIAL_INSTRUMENT"
        - Instead of "interest rate" → "FINANCIAL_CONCEPT"
        
        Return a JSON object where keys are concept type names and values are brief descriptions.
        Example: {"ORGANIZATION": "Companies, institutions, agencies", "FINANCIAL_INSTRUMENT": "Stocks, bonds, funds"}
        
        IMPORTANT: Return ONLY a JSON object. No explanations, no markdown, no code blocks.
        Focus on the conceptual framework, not specific entities."""
        
        user_prompt = f"""Analyze these {len(batch_documents)} financial documents and identify the TYPES of concepts that exist:

{combined_text[:3000]}  # Limit to avoid token limits

Return a JSON object with concept type names as keys and brief descriptions as values."""
        
        try:
            response = self.llm.simple_chat(user_prompt, system_prompt)
            
            # Parse JSON response - handle markdown code blocks
            json_text = self._extract_json_from_response(response)
            if json_text:
                concept_types = json.loads(json_text)
                return concept_types
            else:
                return {}
                
        except Exception as e:
            print(f"Error extracting concept types from batch: {e}")
            return {}
    
    def extract_relation_types_from_batch(self, batch_documents):
        """Extract relation types from a batch of documents in one LLM call."""
        # Combine batch documents
        combined_text = "\n\n---DOCUMENT_SEPARATOR---\n\n".join(batch_documents)
        
        system_prompt = """You are a relationship ontology expert. Identify the TYPES of relationships that can exist in the financial domain.
        
        Focus on identifying RELATIONSHIP TYPES, not specific relationships between specific entities. For example:
        - Instead of "Apple owns iPhone" → "owns"
        - Instead of "SEC regulates stock market" → "regulates"
        - Instead of "Bank pays interest" → "pays"
        
        Return a JSON list of relationship type names with brief descriptions.
        Example: ["owns", "regulates", "pays", "invests_in", "manages"]
        
        IMPORTANT: Return ONLY a JSON list of strings. No explanations, no markdown, no code blocks.
        Focus on the relationship types that can exist in the financial domain."""
        
        user_prompt = f"""Analyze these {len(batch_documents)} financial documents and identify the TYPES of relationships that can exist:

{combined_text[:3000]}  # Limit to avoid token limits

Return a JSON list of relationship type names."""
        
        try:
            response = self.llm.simple_chat(user_prompt, system_prompt)
            
            # Parse JSON response - handle markdown code blocks
            json_text = self._extract_json_from_response(response)
            if json_text:
                relation_types = json.loads(json_text)
                return [r.strip() for r in relation_types if r.strip()]
            else:
                return []
                
        except Exception as e:
            print(f"Error extracting relation types from batch: {e}")
            return []
    
    def save_ontology(self, ontology, filename="financial_ontology.json"):
        """Save ontology to JSON file."""
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(ontology, f, indent=2, ensure_ascii=False)
            
            print(f"💾 Ontology saved to {filename}")
            return True
        except Exception as e:
            print(f"✗ Error saving ontology: {e}")
            return False
    
    def print_summary(self, ontology):
        """Print ontology summary."""
        print("\n📋 Ontology Summary")
        print("=" * 40)
        
        print(f"📊 Statistics:")
        print(f"   - Concept Types: {ontology['metadata']['concept_type_count']}")
        print(f"   - Relation Types: {ontology['metadata']['relation_type_count']}")
        print(f"   - Corpus Size: {ontology['metadata']['corpus_size']}")
        print(f"   - Ontology Type: {ontology['metadata']['ontology_type']}")
        
        print(f"\n🏷️  Concept Types:")
        for concept_type, description in ontology['concepts'].items():
            print(f"   {concept_type}: {description}")
        
        print(f"\n🔗 Relation Types:")
        for i, rel_type in enumerate(ontology['relations'][:10]):
            print(f"   {i+1}. {rel_type}")
        
        if len(ontology['relations']) > 10:
            print(f"   ... and {len(ontology['relations']) - 10} more relation types")


def main():
    """Main function to run ontology induction."""
    print("🎯 Financial Ontology Induction System")
    print("=" * 50)
    
    # Load configuration
    config = get_config()
    
    # Print configuration
    if config['output']['verbose']:
        print(f"📊 Sample size: {config['sampling']['sample_size']}")
        print(f"📊 Sampling strategy: {config['sampling']['sampling_strategy']}")
        print(f"📊 Batch size: {config['processing']['batch_size']}")
        print()
    
    # Initialize extractor with configuration
    extractor = FinancialOntologyExtractor(config)
    
    # Initialize LLM
    if not extractor.initialize():
        print("❌ Failed to initialize LLM client")
        return
    
    # Load corpus with configured sampling
    documents = extractor.load_corpus(
        sample_size=config['sampling']['sample_size'],
        sampling_strategy=config['sampling']['sampling_strategy']
    )
    if not documents:
        print("❌ Failed to load corpus")
        return
    
    # Run extraction with configured batch processing
    ontology = extractor.run_extraction(
        documents, 
        batch_size=config['processing']['batch_size']
    )
    
    # Print summary
    extractor.print_summary(ontology)
    
    # Save ontology
    filename = config['output']['ontology_filename']
    if extractor.save_ontology(ontology, filename):
        print("\n🎉 Ontology induction completed successfully!")
        print(f"📁 Check '{filename}' for the extracted ontology")
        
        # Calculate cost optimization
        total_batches = (len(documents) - 1) // config['processing']['batch_size'] + 1
        print(f"💰 Cost optimized: Processed {len(documents)} documents in {total_batches} batches")
        print(f"💰 LLM calls reduced by ~{((len(documents) - total_batches) / len(documents) * 100):.1f}%")
        print(f"🎯 Ontology contains conceptual framework only (no specific entities)")
        print(f"📋 Ready for Stage 2: Information Extraction (IE)")
    else:
        print("\n❌ Ontology induction failed!")


if __name__ == "__main__":
    main()

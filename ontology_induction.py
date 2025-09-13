#!/usr/bin/env python3
"""
Ontology Induction System for Knowledge Graph Construction
Implements Stage 1 of the pipeline: LLM-driven ontology creation
"""

import pandas as pd
import json
import os
import time
from typing import Dict, List, Set, Any, Tuple
from collections import defaultdict, Counter
import re

# Import our LLM client
from openrouter_llm_interaction import OpenRouterLLM

class OntologyInduction:
    """
    Main class for ontology induction from financial corpus.
    """
    
    def __init__(self):
        """Initialize the ontology induction system."""
        self.llm = None
        self.concepts = set()
        self.relations = set()
        self.entity_types = {}
        self.corpus = []
        
    def initialize_llm(self):
        """Initialize the LLM client with error handling."""
        try:
            self.llm = OpenRouterLLM()
            print("✓ LLM client initialized successfully")
            return True
        except Exception as e:
            print(f"✗ Error initializing LLM: {e}")
            return False
    
    def load_fiqa_corpus(self, sample_size: int = 20) -> bool:
        """
        Load FiQA dataset as corpus for ontology extraction.
        
        Args:
            sample_size: Number of documents to sample
            
        Returns:
            True if successful, False otherwise
        """
        try:
            print(f"Loading FiQA dataset (sampling {sample_size} documents)...")
            df = pd.read_json("hf://datasets/llamafactory/fiqa/train.json")
            
            # Combine instruction and output for each sample
            documents = []
            for _, row in df.iterrows():
                combined_text = f"{row['instruction']} {row['output']}"
                documents.append(combined_text)
            
            # Sample documents
            if len(documents) > sample_size:
                import random
                self.corpus = random.sample(documents, sample_size)
            else:
                self.corpus = documents
            
            print(f"✓ Loaded {len(self.corpus)} documents")
            return True
            
        except Exception as e:
            print(f"✗ Error loading corpus: {e}")
            return False
    
    def extract_concepts_batch(self, texts: List[str]) -> List[str]:
        """
        Extract concepts from a batch of texts.
        
        Args:
            texts: List of text documents
            
        Returns:
            List of extracted concepts
        """
        if not self.llm:
            return []
        
        # Combine texts for batch processing
        combined_text = "\n\n".join(texts[:3])  # Limit to 3 texts per batch
        
        system_prompt = """You are a financial ontology expert. Extract key financial concepts from the text.
        
        Focus on:
        - Financial entities (companies, stocks, bonds, funds)
        - Financial concepts (interest rates, dividends, taxes)
        - Regulatory bodies (IRS, SEC, etc.)
        - Financial instruments and products
        - Economic indicators
        
        Return concepts as a JSON list of strings. Be specific and avoid generic terms."""
        
        user_prompt = f"""Extract key financial concepts from this text:

{combined_text[:1500]}

Return as JSON list of strings."""
        
        try:
            response = self.llm.simple_chat(user_prompt, system_prompt)
            
            # Parse JSON response
            if response.strip().startswith('[') and response.strip().endswith(']'):
                concepts = json.loads(response.strip())
                return [concept.strip() for concept in concepts if concept.strip()]
            else:
                # Fallback: extract from text
                concepts = re.findall(r'"([^"]+)"', response)
                return [concept.strip() for concept in concepts if concept.strip()]
                
        except Exception as e:
            print(f"Error extracting concepts: {e}")
            return []
    
    def extract_relations_batch(self, texts: List[str], concepts: List[str]) -> List[Tuple[str, str, str]]:
        """
        Extract relations between concepts from texts.
        
        Args:
            texts: List of text documents
            concepts: List of concepts to find relations for
            
        Returns:
            List of (subject, relation, object) tuples
        """
        if not self.llm or len(concepts) < 2:
            return []
        
        combined_text = "\n\n".join(texts[:2])  # Limit to 2 texts
        
        system_prompt = """You are a relationship extraction expert. Find relationships between financial concepts.
        
        Common financial relationships:
        - owns, invests_in, manages
        - regulates, governs, oversees  
        - affects, influences, impacts
        - pays, receives, distributes
        - trades, exchanges, converts
        
        Return as JSON list of objects: [{"subject": "X", "relation": "Y", "object": "Z"}]"""
        
        user_prompt = f"""Given these concepts: {', '.join(concepts[:10])}

Find relationships between them in this text:

{combined_text[:1500]}

Return as JSON list of relationship objects."""
        
        try:
            response = self.llm.simple_chat(user_prompt, system_prompt)
            
            if response.strip().startswith('[') and response.strip().endswith(']'):
                relations_data = json.loads(response.strip())
                relations = []
                for rel in relations_data:
                    if isinstance(rel, dict) and all(key in rel for key in ['subject', 'relation', 'object']):
                        relations.append((rel['subject'], rel['relation'], rel['object']))
                return relations
            else:
                return []
                
        except Exception as e:
            print(f"Error extracting relations: {e}")
            return []
    
    def categorize_entities(self, concepts: List[str]) -> Dict[str, List[str]]:
        """
        Categorize concepts into entity types.
        
        Args:
            concepts: List of concepts to categorize
            
        Returns:
            Dictionary mapping entity types to concept lists
        """
        if not self.llm or not concepts:
            return {}
        
        system_prompt = """You are a financial entity classification expert. Categorize concepts into these types:

- ORGANIZATION: Companies, institutions, agencies (Apple Inc., IRS, SEC)
- FINANCIAL_INSTRUMENT: Stocks, bonds, funds, derivatives (AAPL stock, Treasury bonds)
- FINANCIAL_CONCEPT: Abstract ideas (interest rate, dividend, tax)
- CURRENCY: Currencies (USD, EUR, Bitcoin)
- PERSON: Individuals (Warren Buffett, CEO names)
- LOCATION: Places (New York, United States)
- REGULATION: Laws, rules (Dodd-Frank Act, tax code)
- METRIC: Measurements (P/E ratio, GDP, inflation)

Return as JSON object with entity types as keys and concept lists as values."""
        
        user_prompt = f"""Categorize these financial concepts:

{', '.join(concepts[:15])}

Return as JSON object with entity types as keys and concept lists as values."""
        
        try:
            response = self.llm.simple_chat(user_prompt, system_prompt)
            
            if response.strip().startswith('{') and response.strip().endswith('}'):
                return json.loads(response.strip())
            else:
                return {}
                
        except Exception as e:
            print(f"Error categorizing entities: {e}")
            return {}
    
    def run_ontology_induction(self) -> Dict[str, Any]:
        """
        Run the complete ontology induction process.
        
        Returns:
            Dictionary containing the extracted ontology
        """
        print("🚀 Starting Ontology Induction Process")
        print("=" * 50)
        
        # Step 1: Initialize LLM
        if not self.initialize_llm():
            return {}
        
        # Step 2: Load corpus
        if not self.load_fiqa_corpus(sample_size=15):
            return {}
        
        # Step 3: Extract concepts in batches
        print("\n📋 Extracting concepts...")
        all_concepts = set()
        
        batch_size = 3
        for i in range(0, len(self.corpus), batch_size):
            batch = self.corpus[i:i+batch_size]
            print(f"  Processing batch {i//batch_size + 1}/{(len(self.corpus)-1)//batch_size + 1}")
            
            concepts = self.extract_concepts_batch(batch)
            all_concepts.update(concepts)
            
            # Add delay to avoid rate limiting
            time.sleep(1)
        
        print(f"✓ Extracted {len(all_concepts)} unique concepts")
        
        # Step 4: Extract relations
        print("\n🔗 Extracting relations...")
        all_relations = set()
        
        for i in range(0, len(self.corpus), batch_size):
            batch = self.corpus[i:i+batch_size]
            print(f"  Processing batch {i//batch_size + 1}/{(len(self.corpus)-1)//batch_size + 1}")
            
            relations = self.extract_relations_batch(batch, list(all_concepts))
            all_relations.update(relations)
            
            time.sleep(1)
        
        print(f"✓ Extracted {len(all_relations)} unique relations")
        
        # Step 5: Categorize entities
        print("\n🏷️  Categorizing entity types...")
        entity_types = self.categorize_entities(list(all_concepts))
        print(f"✓ Categorized into {len(entity_types)} entity types")
        
        # Step 6: Compile ontology
        ontology = {
            'concepts': list(all_concepts),
            'relations': list(all_relations),
            'entity_types': entity_types,
            'metadata': {
                'corpus_size': len(self.corpus),
                'concept_count': len(all_concepts),
                'relation_count': len(all_relations),
                'entity_type_count': len(entity_types),
                'extraction_timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            }
        }
        
        return ontology
    
    def save_ontology(self, ontology: Dict[str, Any], filename: str = "extracted_ontology.json"):
        """
        Save the ontology to a JSON file.
        
        Args:
            ontology: The ontology dictionary
            filename: Output filename
        """
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(ontology, f, indent=2, ensure_ascii=False)
            
            print(f"\n💾 Ontology saved to {filename}")
            print(f"📊 Summary:")
            print(f"   - Concepts: {ontology['metadata']['concept_count']}")
            print(f"   - Relations: {ontology['metadata']['relation_count']}")
            print(f"   - Entity Types: {ontology['metadata']['entity_type_count']}")
            print(f"   - Corpus Size: {ontology['metadata']['corpus_size']}")
            
        except Exception as e:
            print(f"✗ Error saving ontology: {e}")
    
    def print_ontology_summary(self, ontology: Dict[str, Any]):
        """
        Print a summary of the extracted ontology.
        
        Args:
            ontology: The ontology dictionary
        """
        print("\n📋 Ontology Summary")
        print("=" * 30)
        
        print(f"\n🏷️  Entity Types ({len(ontology['entity_types'])}):")
        for entity_type, concepts in ontology['entity_types'].items():
            print(f"   {entity_type}: {len(concepts)} concepts")
            if concepts:
                print(f"      Examples: {', '.join(concepts[:3])}")
        
        print(f"\n🔗 Sample Relations ({len(ontology['relations'])} total):")
        for i, (subj, rel, obj) in enumerate(ontology['relations'][:5]):
            print(f"   {i+1}. {subj} --[{rel}]--> {obj}")
        
        print(f"\n📝 Sample Concepts ({len(ontology['concepts'])} total):")
        print(f"   {', '.join(ontology['concepts'][:10])}")


def main():
    """
    Main function to run ontology induction.
    """
    print("🎯 Knowledge Graph Ontology Induction")
    print("=" * 50)
    
    # Initialize the system
    induction = OntologyInduction()
    
    # Run ontology induction
    ontology = induction.run_ontology_induction()
    
    if ontology:
        # Print summary
        induction.print_ontology_summary(ontology)
        
        # Save ontology
        induction.save_ontology(ontology)
        
        print("\n🎉 Ontology induction completed successfully!")
    else:
        print("\n❌ Ontology induction failed!")


if __name__ == "__main__":
    main()

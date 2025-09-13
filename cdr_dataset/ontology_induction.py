#!/usr/bin/env python3
"""
Ontology Induction for CDR Dataset.
Creates a biomedical ontology by analyzing the CDR dataset structure and content.
"""

import json
import os
import sys
import time
from typing import Dict, List, Set, Any
import random

# Add parent directory to path to import LLM client
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openrouter_llm_interaction import OpenRouterLLM

class CDROntologyInduction:
    """
    Induces a biomedical ontology from CDR dataset.
    """
    
    def __init__(self, cdr_data_path: str = "cdr_processed.json"):
        """
        Initialize the ontology induction system.
        
        Args:
            cdr_data_path: Path to the processed CDR data
        """
        self.cdr_data_path = cdr_data_path
        self.llm = OpenRouterLLM()
        self.ontology = {
            "concepts": {},
            "relations": []
        }
        
    def load_cdr_sample(self, sample_size: int = 50):
        """
        Load a sample of CDR data for ontology induction.
        
        Args:
            sample_size: Number of documents to sample for analysis
        """
        try:
            print(f"🧬 Loading CDR sample ({sample_size} documents)...")
            
            with open(self.cdr_data_path, 'r', encoding='utf-8') as f:
                all_data = json.load(f)
            
            # Sample documents for ontology induction
            if len(all_data) > sample_size:
                sample_data = random.sample(all_data, sample_size)
            else:
                sample_data = all_data
                
            print(f"✓ Loaded {len(sample_data)} documents for ontology induction")
            return sample_data
            
        except Exception as e:
            print(f"✗ Error loading CDR data: {e}")
            return []
    
    def analyze_entity_types(self, sample_data: List[Dict]) -> Set[str]:
        """
        Analyze entity types from the CDR sample.
        
        Args:
            sample_data: Sample of CDR documents
            
        Returns:
            Set of entity types found in the data
        """
        entity_types = set()
        
        for doc in sample_data:
            if 'entities' in doc:
                for entity in doc['entities']:
                    if 'type' in entity:
                        entity_types.add(entity['type'])
        
        return entity_types
    
    def analyze_relation_types(self, sample_data: List[Dict]) -> Set[str]:
        """
        Analyze relation types from the CDR sample.
        
        Args:
            sample_data: Sample of CDR documents
            
        Returns:
            Set of relation types found in the data
        """
        relation_types = set()
        
        for doc in sample_data:
            if 'relations' in doc:
                for relation in doc['relations']:
                    if 'type' in relation:
                        relation_types.add(relation['type'])
        
        return relation_types
    
    def create_ontology_prompt(self, entity_types: Set[str], relation_types: Set[str], sample_texts: List[str]) -> str:
        """
        Create a prompt for LLM to generate biomedical ontology.
        
        Args:
            entity_types: Set of entity types found in data
            relation_types: Set of relation types found in data
            sample_texts: Sample document texts
            
        Returns:
            Formatted prompt for LLM
        """
        sample_text = "\n\n".join(sample_texts[:5])  # Use first 5 documents
        
        prompt = f"""
You are an expert in biomedical knowledge representation and ontology design. I need you to create a comprehensive ontology for the BioCreative V Chemical Disease Relation (CDR) dataset, which contains biomedical literature with chemical-disease relationships.

Based on the analysis of the dataset, I found the following entity types: {', '.join(sorted(entity_types))}
And these relation types: {', '.join(sorted(relation_types))}

Here are some sample documents from the dataset:

{sample_text}

Please create a comprehensive biomedical ontology with:

1. **CONCEPT TYPES**: Define concept types (entity categories) that would be useful for biomedical knowledge extraction. These should be broader categories that can encompass the specific entity types found in the data, plus additional relevant categories for biomedical knowledge.

2. **RELATION TYPES**: Define relation types that would be useful for biomedical knowledge extraction. These should be broader relation categories that can encompass the specific relation types found in the data, plus additional relevant relations for biomedical knowledge.

The ontology should be designed for biomedical knowledge extraction, specifically focusing on:
- Chemical compounds, drugs, and pharmaceutical substances
- Diseases, disorders, and medical conditions
- Biological processes, pathways, and mechanisms
- Drug-disease interactions, side effects, and therapeutic effects
- Molecular and cellular relationships
- Clinical and pharmacological relationships

Please provide your response in the following JSON format:

{{
  "concepts": {{
    "CONCEPT_TYPE_1": "Description of what this concept type represents",
    "CONCEPT_TYPE_2": "Description of what this concept type represents",
    ...
  }},
  "relations": [
    "relation_type_1",
    "relation_type_2",
    ...
  ]
}}

Make sure the ontology is comprehensive and suitable for biomedical knowledge extraction from scientific literature.
"""
        return prompt
    
    def induce_ontology(self, sample_size: int = 50):
        """
        Induce ontology from CDR dataset using LLM.
        
        Args:
            sample_size: Number of documents to sample for analysis
        """
        print("🧠 Starting CDR Ontology Induction...")
        print("=" * 50)
        
        # Load sample data
        sample_data = self.load_cdr_sample(sample_size)
        if not sample_data:
            print("✗ No data available for ontology induction")
            return
        
        # Analyze existing entity and relation types
        print("\n📊 Analyzing existing entity and relation types...")
        entity_types = self.analyze_entity_types(sample_data)
        relation_types = self.analyze_relation_types(sample_data)
        
        print(f"✓ Found {len(entity_types)} entity types: {', '.join(sorted(entity_types))}")
        print(f"✓ Found {len(relation_types)} relation types: {', '.join(sorted(relation_types))}")
        
        # Extract sample texts for LLM analysis
        sample_texts = []
        for doc in sample_data[:10]:  # Use first 10 documents for text analysis
            # Combine title and abstract
            text = f"{doc.get('title', '')} {doc.get('abstract', '')}"
            sample_texts.append(text[:1000])  # Limit text length
        
        # Create and send prompt to LLM
        print("\n🤖 Generating ontology using LLM...")
        prompt = self.create_ontology_prompt(entity_types, relation_types, sample_texts)
        
        try:
            response = self.llm.simple_chat(prompt)
            
            # Parse LLM response
            print("📝 Parsing LLM response...")
            
            # Try to extract JSON from response
            if "```json" in response:
                json_start = response.find("```json") + 7
                json_end = response.find("```", json_start)
                json_str = response[json_start:json_end].strip()
            elif "{" in response and "}" in response:
                json_start = response.find("{")
                json_end = response.rfind("}") + 1
                json_str = response[json_start:json_end]
            else:
                json_str = response
            
            # Parse JSON
            try:
                self.ontology = json.loads(json_str)
                print("✓ Successfully parsed ontology from LLM response")
            except json.JSONDecodeError as e:
                print(f"✗ JSON parsing failed: {e}")
                print("Response:", response[:500])
                # Create default ontology if parsing fails
                self.create_default_ontology()
                return
            
        except Exception as e:
            print(f"✗ LLM call failed: {e}")
            # Create default ontology if LLM fails
            self.create_default_ontology()
            return
        
        # Save ontology
        self.save_ontology()
        
        # Print summary
        self.print_ontology_summary()
    
    def create_default_ontology(self):
        """
        Create a default biomedical ontology if LLM fails.
        """
        print("📝 Creating default biomedical ontology...")
        
        self.ontology = {
            "concepts": {
                "CHEMICAL": "Chemical compounds, drugs, pharmaceutical substances, and molecular entities",
                "DISEASE": "Diseases, disorders, medical conditions, and pathological states",
                "BIOLOGICAL_PROCESS": "Biological processes, pathways, and molecular mechanisms",
                "ORGAN": "Organs, tissues, and anatomical structures",
                "CELL": "Cell types, cellular components, and cellular processes",
                "PROTEIN": "Proteins, enzymes, and protein complexes",
                "GENE": "Genes, genetic variants, and genetic elements",
                "SYMPTOM": "Symptoms, signs, and clinical manifestations",
                "TREATMENT": "Treatments, therapies, and medical interventions",
                "DOSAGE": "Dosage forms, concentrations, and administration routes"
            },
            "relations": [
                "causes",
                "treats",
                "prevents",
                "induces",
                "inhibits",
                "activates",
                "binds_to",
                "metabolizes",
                "interacts_with",
                "associated_with",
                "contraindicated_with",
                "side_effect_of",
                "therapeutic_effect_of",
                "mechanism_of_action",
                "targets",
                "expressed_in",
                "located_in",
                "part_of",
                "regulates",
                "modulates"
            ]
        }
        
        print("✓ Default ontology created")
    
    def save_ontology(self, output_path: str = "biomedical_ontology.json"):
        """
        Save the induced ontology to file.
        
        Args:
            output_path: Path to save the ontology
        """
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(self.ontology, f, indent=2, ensure_ascii=False)
            print(f"✓ Ontology saved to {output_path}")
        except Exception as e:
            print(f"✗ Error saving ontology: {e}")
    
    def print_ontology_summary(self):
        """
        Print a summary of the induced ontology.
        """
        print("\n" + "=" * 50)
        print("📋 CDR BIOMEDICAL ONTOLOGY SUMMARY")
        print("=" * 50)
        
        print(f"\n🎯 CONCEPT TYPES ({len(self.ontology.get('concepts', {}))}):")
        for concept_type, description in self.ontology.get('concepts', {}).items():
            print(f"   • {concept_type}: {description}")
        
        print(f"\n🔗 RELATION TYPES ({len(self.ontology.get('relations', []))}):")
        for relation_type in self.ontology.get('relations', []):
            print(f"   • {relation_type}")
        
        print("\n" + "=" * 50)

def main():
    """Main function to run ontology induction."""
    print("🚀 CDR Biomedical Ontology Induction")
    print("=" * 50)
    
    # Initialize ontology induction
    ontology_induction = CDROntologyInduction()
    
    # Run ontology induction with sample of 50 documents
    ontology_induction.induce_ontology(sample_size=50)
    
    print("\n✅ Ontology induction completed!")

if __name__ == "__main__":
    main()

import pandas as pd
import json
import os
from typing import Dict, List, Set, Any, Tuple
from collections import defaultdict, Counter
from openrouter_llm_interaction import OpenRouterLLM
import re

class OntologyExtractor:
    """
    LLM-driven ontology extraction system for knowledge graph construction.
    Extracts concepts, relations, and entity types from a corpus.
    """
    
    def __init__(self, llm_client: OpenRouterLLM):
        """
        Initialize the ontology extractor.
        
        Args:
            llm_client: OpenRouter LLM client for ontology extraction
        """
        self.llm = llm_client
        self.concepts = set()
        self.relations = set()
        self.entity_types = set()
        self.concept_relations = defaultdict(list)
        self.entity_type_mappings = defaultdict(set)
        
    def load_corpus(self, corpus_path: str = None, sample_size: int = 100) -> List[str]:
        """
        Load and sample the corpus for ontology extraction.
        
        Args:
            corpus_path: Path to corpus file (if None, uses FiQA dataset)
            sample_size: Number of documents to sample for ontology extraction
            
        Returns:
            List of document texts
        """
        if corpus_path and os.path.exists(corpus_path):
            with open(corpus_path, 'r', encoding='utf-8') as f:
                documents = json.load(f)
        else:
            # Use FiQA dataset
            df = pd.read_json("hf://datasets/llamafactory/fiqa/train.json")
            documents = []
            
            # Combine instruction and output for each sample
            for _, row in df.iterrows():
                combined_text = f"{row['instruction']} {row['output']}"
                documents.append(combined_text)
        
        # Sample documents for ontology extraction
        if len(documents) > sample_size:
            import random
            documents = random.sample(documents, sample_size)
            
        return documents
    
    def extract_concepts_from_text(self, text: str) -> List[str]:
        """
        Extract key concepts from a single text using LLM.
        
        Args:
            text: Input text to analyze
            
        Returns:
            List of extracted concepts
        """
        system_prompt = """You are an expert in ontology extraction and knowledge graph construction. 
        Your task is to identify key concepts (entities, topics, ideas) from financial text.
        
        Focus on:
        - Financial entities (companies, stocks, bonds, funds, etc.)
        - Financial concepts (interest rates, dividends, taxes, etc.)
        - Regulatory entities (IRS, SEC, etc.)
        - Financial instruments and products
        - Economic indicators and metrics
        
        Return only the most important and specific concepts. Be precise and avoid generic terms.
        Format your response as a JSON list of strings."""
        
        user_prompt = f"""Extract the key financial concepts from this text:

{text[:2000]}  # Limit text length for API efficiency

Return the concepts as a JSON list of strings, focusing on the most important financial entities and concepts."""
        
        try:
            response = self.llm.simple_chat(user_prompt, system_prompt)
            
            # Try to parse JSON response
            if response.startswith('[') and response.endswith(']'):
                concepts = json.loads(response)
                return [concept.strip() for concept in concepts if concept.strip()]
            else:
                # Fallback: extract concepts from text response
                concepts = re.findall(r'"([^"]+)"', response)
                return [concept.strip() for concept in concepts if concept.strip()]
                
        except Exception as e:
            print(f"Error extracting concepts: {e}")
            return []
    
    def extract_relations_from_text(self, text: str, concepts: List[str]) -> List[Tuple[str, str, str]]:
        """
        Extract relations between concepts from text using LLM.
        
        Args:
            text: Input text to analyze
            concepts: List of concepts found in the text
            
        Returns:
            List of (subject, relation, object) tuples
        """
        if len(concepts) < 2:
            return []
            
        system_prompt = """You are an expert in relationship extraction for knowledge graphs.
        Your task is to identify relationships between financial concepts.
        
        Focus on relationships like:
        - owns, invests_in, manages
        - regulates, governs, oversees
        - affects, influences, impacts
        - pays, receives, distributes
        - trades, exchanges, converts
        - calculates, measures, determines
        
        Return relationships as JSON list of objects with 'subject', 'relation', 'object' fields."""
        
        user_prompt = f"""Given these financial concepts: {', '.join(concepts[:10])}

Extract relationships between these concepts from this text:

{text[:2000]}

Return relationships as JSON list of objects with 'subject', 'relation', 'object' fields.
Only include relationships that are explicitly mentioned or strongly implied in the text."""
        
        try:
            response = self.llm.simple_chat(user_prompt, system_prompt)
            
            if response.startswith('[') and response.endswith(']'):
                relations_data = json.loads(response)
                relations = []
                for rel in relations_data:
                    if all(key in rel for key in ['subject', 'relation', 'object']):
                        relations.append((rel['subject'], rel['relation'], rel['object']))
                return relations
            else:
                return []
                
        except Exception as e:
            print(f"Error extracting relations: {e}")
            return []
    
    def categorize_entity_types(self, concepts: List[str]) -> Dict[str, List[str]]:
        """
        Categorize concepts into entity types using LLM.
        
        Args:
            concepts: List of concepts to categorize
            
        Returns:
            Dictionary mapping entity types to lists of concepts
        """
        system_prompt = """You are an expert in financial entity classification.
        Categorize financial concepts into these entity types:
        
        - ORGANIZATION: Companies, institutions, agencies (e.g., Apple Inc., IRS, SEC)
        - FINANCIAL_INSTRUMENT: Stocks, bonds, funds, derivatives (e.g., AAPL stock, Treasury bonds)
        - FINANCIAL_CONCEPT: Abstract financial ideas (e.g., interest rate, dividend, tax)
        - CURRENCY: Currencies and monetary units (e.g., USD, EUR, Bitcoin)
        - PERSON: Individuals (e.g., Warren Buffett, CEO names)
        - LOCATION: Places (e.g., New York, United States)
        - REGULATION: Laws, rules, policies (e.g., Dodd-Frank Act, tax code)
        - METRIC: Measurements and indicators (e.g., P/E ratio, GDP, inflation rate)
        
        Return as JSON object with entity types as keys and lists of concepts as values."""
        
        user_prompt = f"""Categorize these financial concepts into entity types:

{', '.join(concepts[:20])}

Return as JSON object with entity types as keys and lists of concepts as values."""
        
        try:
            response = self.llm.simple_chat(user_prompt, system_prompt)
            
            if response.startswith('{') and response.endswith('}'):
                entity_types = json.loads(response)
                return entity_types
            else:
                return {}
                
        except Exception as e:
            print(f"Error categorizing entity types: {e}")
            return {}
    
    def extract_ontology_from_corpus(self, documents: List[str]) -> Dict[str, Any]:
        """
        Extract complete ontology from corpus.
        
        Args:
            documents: List of document texts
            
        Returns:
            Dictionary containing the extracted ontology
        """
        print(f"Extracting ontology from {len(documents)} documents...")
        
        all_concepts = set()
        all_relations = set()
        all_entity_types = defaultdict(set)
        
        for i, doc in enumerate(documents):
            print(f"Processing document {i+1}/{len(documents)}")
            
            # Extract concepts
            concepts = self.extract_concepts_from_text(doc)
            all_concepts.update(concepts)
            
            # Extract relations
            relations = self.extract_relations_from_text(doc, concepts)
            all_relations.update(relations)
            
            # Categorize entity types (do this less frequently to save API calls)
            if i % 10 == 0 and concepts:
                entity_types = self.categorize_entity_types(concepts)
                for entity_type, type_concepts in entity_types.items():
                    all_entity_types[entity_type].update(type_concepts)
        
        # Final categorization of all concepts
        print("Performing final entity type categorization...")
        final_entity_types = self.categorize_entity_types(list(all_concepts))
        
        ontology = {
            'concepts': list(all_concepts),
            'relations': list(all_relations),
            'entity_types': final_entity_types,
            'concept_count': len(all_concepts),
            'relation_count': len(all_relations),
            'entity_type_count': len(final_entity_types)
        }
        
        return ontology
    
    def refine_ontology(self, ontology: Dict[str, Any]) -> Dict[str, Any]:
        """
        Refine the extracted ontology using LLM-based validation.
        
        Args:
            ontology: Raw extracted ontology
            
        Returns:
            Refined ontology
        """
        print("Refining ontology...")
        
        system_prompt = """You are an expert in ontology refinement for knowledge graphs.
        Your task is to clean, consolidate, and improve the extracted ontology.
        
        Focus on:
        - Removing duplicates and near-duplicates
        - Standardizing concept names
        - Validating relationships
        - Ensuring consistency
        - Adding missing important concepts
        
        Return the refined ontology in the same JSON format."""
        
        user_prompt = f"""Refine this financial ontology:

Concepts: {ontology['concepts'][:20]}...
Relations: {ontology['relations'][:10]}...
Entity Types: {ontology['entity_types']}

Please clean, consolidate, and improve this ontology. Remove duplicates, standardize names, 
and ensure all concepts and relations are valid and consistent."""
        
        try:
            response = self.llm.simple_chat(user_prompt, system_prompt)
            
            if response.startswith('{') and response.endswith('}'):
                refined_ontology = json.loads(response)
                return refined_ontology
            else:
                return ontology
                
        except Exception as e:
            print(f"Error refining ontology: {e}")
            return ontology
    
    def save_ontology(self, ontology: Dict[str, Any], output_path: str = "ontology.json"):
        """
        Save the ontology to a JSON file.
        
        Args:
            ontology: The ontology dictionary
            output_path: Path to save the ontology
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(ontology, f, indent=2, ensure_ascii=False)
        
        print(f"Ontology saved to {output_path}")
        print(f"Summary:")
        print(f"  - Concepts: {ontology.get('concept_count', 0)}")
        print(f"  - Relations: {ontology.get('relation_count', 0)}")
        print(f"  - Entity Types: {ontology.get('entity_type_count', 0)}")


def main():
    """
    Main function to run ontology extraction.
    """
    # Initialize LLM client
    try:
        llm = OpenRouterLLM()
    except Exception as e:
        print(f"Error initializing LLM client: {e}")
        return
    
    # Initialize ontology extractor
    extractor = OntologyExtractor(llm)
    
    # Load corpus
    print("Loading corpus...")
    documents = extractor.load_corpus(sample_size=50)  # Start with smaller sample
    print(f"Loaded {len(documents)} documents")
    
    # Extract ontology
    ontology = extractor.extract_ontology_from_corpus(documents)
    
    # Refine ontology
    refined_ontology = extractor.refine_ontology(ontology)
    
    # Save ontology
    extractor.save_ontology(refined_ontology)
    
    print("Ontology extraction completed!")


if __name__ == "__main__":
    main()

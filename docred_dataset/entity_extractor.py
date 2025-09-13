#!/usr/bin/env python3
"""
Entity Extraction Module for DocRED Information Extraction (IE).
Uses rule-based extraction for general knowledge entities.
"""

import re
import json
from typing import Dict, List, Set, Tuple, Any
from collections import defaultdict
import sys
import os

# Add parent directory to path to import LLM client
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openrouter_llm_interaction import OpenRouterLLM
from ie_config import get_config

class DocREDEntityExtractor:
    """
    Efficient entity extractor for general knowledge using rule-based patterns.
    """
    
    def __init__(self, ontology_path: str = "general_ontology.json"):
        """
        Initialize the entity extractor.
        
        Args:
            ontology_path: Path to the ontology file
        """
        self.config = get_config()
        self.llm = None
        self.ontology = None
        self.concept_types = {}
        self.rule_patterns = self.config['rule_patterns']
        
        # Load ontology
        self.load_ontology(ontology_path)
        
        # Initialize LLM for fallback cases (only if enabled)
        if self.config['entity']['use_llm_fallback']:
            self.initialize_llm()
        else:
            print("✓ LLM fallback disabled - using rule-based extraction only")
    
    def load_ontology(self, ontology_path: str):
        """Load the ontology from JSON file."""
        try:
            if os.path.exists(ontology_path):
                with open(ontology_path, 'r', encoding='utf-8') as f:
                    self.ontology = json.load(f)
                self.concept_types = self.ontology.get('concepts', {})
                print(f"✓ Loaded ontology with {len(self.concept_types)} concept types")
            else:
                print(f"⚠️ Ontology file not found: {ontology_path}")
                # Use default concept types
                self.concept_types = {
                    "PERSON": "People and individuals",
                    "ORGANIZATION": "Organizations and institutions",
                    "LOCATION": "Places and locations",
                    "EVENT": "Events and occurrences",
                    "CONCEPT": "Abstract concepts and ideas",
                    "TIME": "Temporal expressions",
                    "MISC": "Miscellaneous entities"
                }
        except Exception as e:
            print(f"✗ Error loading ontology: {e}")
            self.concept_types = {}
    
    def initialize_llm(self):
        """Initialize LLM client for fallback extraction."""
        try:
            self.llm = OpenRouterLLM()
            print("✓ LLM client initialized for fallback extraction")
        except Exception as e:
            print(f"✗ LLM initialization failed: {e}")
            self.llm = None
    
    def extract_entities_rule_based(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract entities using rule-based patterns.
        
        Args:
            text: Input text to extract entities from
            
        Returns:
            List of extracted entities with metadata
        """
        entities = []
        
        for concept_type, patterns in self.rule_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    entity_text = match.group(0).strip()
                    start_pos = match.start()
                    end_pos = match.end()
                    
                    # Create entity object
                    entity = {
                        "text": entity_text,
                        "type": concept_type,
                        "start": start_pos,
                        "end": end_pos,
                        "confidence": 0.8,  # High confidence for rule-based
                        "method": "rule_based"
                    }
                    
                    # Avoid duplicates
                    if not any(e["text"] == entity_text and e["start"] == start_pos for e in entities):
                        entities.append(entity)
        
        return entities
    
    def extract_entities_llm(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract entities using LLM (fallback method).
        
        Args:
            text: Input text to extract entities from
            
        Returns:
            List of extracted entities with metadata
        """
        if not self.llm:
            return []
        
        # Create prompt for entity extraction
        concept_types_str = ", ".join(self.concept_types.keys())
        prompt = f"""
Extract entities from the following text and classify them into these types: {concept_types_str}

Text: {text[:1000]}

Please return a JSON list of entities in this format:
[
  {{"text": "entity_text", "type": "ENTITY_TYPE", "start": position, "end": position}}
]

Only extract clear, unambiguous entities. Be conservative and accurate.
"""
        
        try:
            response = self.llm.simple_chat(prompt)
            
            # Parse JSON response
            if "[" in response and "]" in response:
                json_start = response.find("[")
                json_end = response.rfind("]") + 1
                json_str = response[json_start:json_end]
                
                entities = json.loads(json_str)
                
                # Add metadata
                for entity in entities:
                    entity["confidence"] = 0.6  # Lower confidence for LLM
                    entity["method"] = "llm"
                
                return entities
            else:
                return []
                
        except Exception as e:
            print(f"✗ LLM entity extraction failed: {e}")
            return []
    
    def extract_entities(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract entities from text using hybrid approach.
        
        Args:
            text: Input text to extract entities from
            
        Returns:
            List of extracted entities with metadata
        """
        # Start with rule-based extraction
        entities = self.extract_entities_rule_based(text)
        
        # Use LLM fallback if enabled and confidence is low
        if (self.config['entity']['use_llm_fallback'] and 
            len(entities) < self.config['entity']['max_entities_per_doc'] * 0.5):
            
            llm_entities = self.extract_entities_llm(text)
            
            # Merge entities, avoiding duplicates
            for llm_entity in llm_entities:
                if not any(e["text"] == llm_entity["text"] and 
                          abs(e["start"] - llm_entity["start"]) < 10 for e in entities):
                    entities.append(llm_entity)
        
        # Limit number of entities
        max_entities = self.config['entity']['max_entities_per_doc']
        if len(entities) > max_entities:
            # Sort by confidence and take top entities
            entities.sort(key=lambda x: x["confidence"], reverse=True)
            entities = entities[:max_entities]
        
        return entities
    
    def extract_entities_from_document(self, document: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Extract entities from a DocRED document.
        
        Args:
            document: DocRED document with 'sents' field
            
        Returns:
            List of extracted entities
        """
        # Combine all sentences into text
        if 'sents' in document:
            text = " ".join([" ".join(sentence) for sentence in document['sents']])
        else:
            text = document.get('title', '')
        
        # Extract entities
        entities = self.extract_entities(text)
        
        # Add document metadata
        for entity in entities:
            entity["document_id"] = document.get('title', 'unknown')
            entity["document_title"] = document.get('title', 'unknown')
        
        return entities

def main():
    """Test the entity extractor."""
    print("🧪 Testing DocRED Entity Extractor")
    print("=" * 50)
    
    # Initialize extractor
    extractor = DocREDEntityExtractor()
    
    # Test with sample text
    sample_text = """
    Apple Inc. was founded by Steve Jobs in Cupertino, California in 1976. 
    The company is headquartered in the United States and has offices worldwide.
    Tim Cook is the current CEO of Apple.
    """
    
    print(f"📝 Sample text: {sample_text}")
    print("\n🔍 Extracting entities...")
    
    entities = extractor.extract_entities(sample_text)
    
    print(f"\n✓ Extracted {len(entities)} entities:")
    for entity in entities:
        print(f"   • {entity['text']} ({entity['type']}) - confidence: {entity['confidence']:.2f}")
    
    print("\n✅ Entity extraction test completed!")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Entity Extraction Module for Information Extraction (IE).
Uses rule-based extraction with LLM fallback for complex cases.
"""

import re
import json
from typing import Dict, List, Set, Tuple, Any
from collections import defaultdict
import sys
import os

# Add parent directory to path to import ontology and LLM client
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openrouter_llm_interaction import OpenRouterLLM
from ie_config import get_config

class EntityExtractor:
    """
    Efficient entity extractor using rule-based patterns with LLM fallback.
    """
    
    def __init__(self, ontology_path: str = "../financial_ontology.json"):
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
            with open(ontology_path, 'r', encoding='utf-8') as f:
                self.ontology = json.load(f)
            
            self.concept_types = self.ontology.get('concepts', {})
            print(f"✓ Loaded ontology with {len(self.concept_types)} concept types")
            
        except Exception as e:
            print(f"✗ Error loading ontology: {e}")
            self.concept_types = {}
    
    def initialize_llm(self):
        """Initialize LLM client for fallback extraction."""
        try:
            self.llm = OpenRouterLLM()
            print("✓ LLM client initialized for entity extraction")
        except Exception as e:
            print(f"✗ Error initializing LLM: {e}")
            self.llm = None
    
    def extract_entities_rule_based(self, text: str) -> Dict[str, List[Dict[str, Any]]]:
        """
        Extract entities using rule-based patterns.
        
        Args:
            text: Input text to extract entities from
            
        Returns:
            Dictionary mapping concept types to lists of extracted entities
        """
        entities = defaultdict(list)
        
        for concept_type, patterns in self.rule_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    entity_text = match.group(0).strip()
                    
                    # Calculate confidence based on pattern specificity
                    confidence = self._calculate_confidence(entity_text, pattern, concept_type)
                    
                    if confidence >= self.config['entity']['confidence_threshold']:
                        entity = {
                            'text': entity_text,
                            'start': match.start(),
                            'end': match.end(),
                            'concept_type': concept_type,
                            'confidence': confidence,
                            'extraction_method': 'rule_based'
                        }
                        entities[concept_type].append(entity)
        
        return dict(entities)
    
    def _calculate_confidence(self, entity_text: str, pattern: str, concept_type: str) -> float:
        """
        Calculate confidence score for extracted entity.
        
        Args:
            entity_text: The extracted entity text
            pattern: The pattern that matched
            concept_type: The concept type
            
        Returns:
            Confidence score between 0.0 and 1.0
        """
        confidence = 0.5  # Base confidence
        
        # Increase confidence for specific patterns
        if r"\b[A-Z]{2,4}\b" in pattern:  # Acronym patterns
            confidence += 0.3
        if r"Inc\.?" in pattern or r"Corp\.?" in pattern:  # Company patterns
            confidence += 0.2
        if r"Bank" in pattern or r"Financial" in pattern:  # Financial institution patterns
            confidence += 0.2
        
        # Decrease confidence for very short entities
        if len(entity_text) < 3:
            confidence -= 0.2
        
        # Increase confidence for entities with proper capitalization
        if entity_text[0].isupper():
            confidence += 0.1
        
        return min(1.0, max(0.0, confidence))
    
    def extract_entities_llm(self, text: str, concept_types: List[str] = None) -> Dict[str, List[Dict[str, Any]]]:
        """
        Extract entities using LLM for complex cases.
        
        Args:
            text: Input text to extract entities from
            concept_types: Specific concept types to focus on
            
        Returns:
            Dictionary mapping concept types to lists of extracted entities
        """
        if not self.llm:
            return {}
        
        if concept_types is None:
            concept_types = list(self.concept_types.keys())
        
        system_prompt = """You are a financial entity extraction expert. Extract specific entities from the text based on the given concept types.
        
        For each concept type, extract specific instances (not the concept type itself).
        Return as JSON object with concept types as keys and lists of entity objects as values.
        
        Each entity object should have: {"text": "entity name", "start": position, "end": position, "confidence": 0.0-1.0}
        
        IMPORTANT: Return ONLY a JSON object. No explanations, no markdown, no code blocks."""
        
        user_prompt = f"""Extract specific entities from this text based on these concept types:

Concept Types: {', '.join(concept_types[:10])}

Text: {text[:2000]}

Return as JSON object with concept types as keys and entity lists as values."""
        
        try:
            response = self.llm.simple_chat(user_prompt, system_prompt)
            
            # Parse JSON response
            json_text = self._extract_json_from_response(response)
            if json_text:
                entities = json.loads(json_text)
                return entities
            else:
                return {}
                
        except Exception as e:
            print(f"Error in LLM entity extraction: {e}")
            return {}
    
    def _extract_json_from_response(self, response: str) -> str:
        """Extract JSON from LLM response that might be wrapped in markdown."""
        # Try to find JSON in markdown code blocks
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
        if json_match:
            return json_match.group(1).strip()
        
        # Look for JSON without code blocks
        json_match = re.search(r'(\{.*?\})', response, re.DOTALL)
        if json_match:
            return json_match.group(1).strip()
        
        return None
    
    def extract_entities_hybrid(self, text: str) -> Dict[str, List[Dict[str, Any]]]:
        """
        Extract entities using hybrid approach: rule-based first, LLM for low-confidence cases.
        
        Args:
            text: Input text to extract entities from
            
        Returns:
            Dictionary mapping concept types to lists of extracted entities
        """
        all_entities = defaultdict(list)
        
        # Step 1: Rule-based extraction
        if self.config['entity']['use_rule_based']:
            rule_entities = self.extract_entities_rule_based(text)
            for concept_type, entities in rule_entities.items():
                all_entities[concept_type].extend(entities)
        
        # Step 2: Identify low-confidence areas for LLM extraction
        if self.config['entity']['use_llm_fallback'] and self.llm:
            low_confidence_types = []
            
            # Find concept types with few or low-confidence extractions
            for concept_type in self.concept_types.keys():
                entities = all_entities.get(concept_type, [])
                if not entities or any(e['confidence'] < self.config['entity']['confidence_threshold'] for e in entities):
                    low_confidence_types.append(concept_type)
            
            # Use LLM for low-confidence concept types
            if low_confidence_types:
                llm_entities = self.extract_entities_llm(text, low_confidence_types)
                for concept_type, entities in llm_entities.items():
                    # Add LLM entities, avoiding duplicates
                    existing_texts = {e['text'] for e in all_entities[concept_type]}
                    for entity in entities:
                        if entity['text'] not in existing_texts:
                            entity['extraction_method'] = 'llm_fallback'
                            all_entities[concept_type].append(entity)
        
        # Step 3: Post-process and deduplicate
        processed_entities = {}
        for concept_type, entities in all_entities.items():
            # Remove duplicates and sort by confidence
            unique_entities = self._deduplicate_entities(entities)
            unique_entities.sort(key=lambda x: x['confidence'], reverse=True)
            
            # Limit number of entities per concept type
            max_entities = self.config['entity']['max_entities_per_doc'] // len(self.concept_types)
            processed_entities[concept_type] = unique_entities[:max_entities]
        
        return processed_entities
    
    def _deduplicate_entities(self, entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Remove duplicate entities, keeping the one with highest confidence.
        
        Args:
            entities: List of entity dictionaries
            
        Returns:
            List of unique entities
        """
        seen = {}
        for entity in entities:
            text = entity['text'].lower()
            if text not in seen or entity['confidence'] > seen[text]['confidence']:
                seen[text] = entity
        
        return list(seen.values())
    
    def extract_entities_from_batch(self, documents: List[str]) -> List[Dict[str, Any]]:
        """
        Extract entities from a batch of documents.
        
        Args:
            documents: List of document texts
            
        Returns:
            List of extraction results for each document
        """
        results = []
        
        for i, doc in enumerate(documents):
            if self.config['output']['verbose']:
                print(f"  Extracting entities from document {i+1}/{len(documents)}")
            
            entities = self.extract_entities_hybrid(doc)
            
            result = {
                'document_id': i,
                'text_length': len(doc),
                'entities': entities,
                'entity_count': sum(len(entities) for entities in entities.values()),
                'concept_types_found': list(entities.keys())
            }
            
            results.append(result)
        
        return results


def main():
    """Test the entity extractor."""
    print("🔍 Testing Entity Extractor")
    print("=" * 40)
    
    # Initialize extractor
    extractor = EntityExtractor()
    
    # Test with sample text
    sample_text = """
    Apple Inc. is a technology company that trades on NASDAQ under the ticker AAPL.
    The Federal Reserve regulates monetary policy in the United States.
    Goldman Sachs is a major investment bank that manages billions in assets.
    The SEC oversees securities markets and protects investors.
    """
    
    print("Sample text:", sample_text[:100] + "...")
    
    # Extract entities
    entities = extractor.extract_entities_hybrid(sample_text)
    
    print(f"\nExtracted entities:")
    for concept_type, entity_list in entities.items():
        print(f"  {concept_type}: {len(entity_list)} entities")
        for entity in entity_list[:3]:  # Show first 3
            print(f"    - {entity['text']} (confidence: {entity['confidence']:.2f})")


if __name__ == "__main__":
    main()

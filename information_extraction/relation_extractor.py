#!/usr/bin/env python3
"""
Relation Extraction Module for Information Extraction (IE).
Uses pattern matching with LLM fallback for complex relations.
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

class RelationExtractor:
    """
    Efficient relation extractor using pattern matching with LLM fallback.
    """
    
    def __init__(self, ontology_path: str = "../financial_ontology.json"):
        """
        Initialize the relation extractor.
        
        Args:
            ontology_path: Path to the ontology file
        """
        self.config = get_config()
        self.llm = None
        self.ontology = None
        self.relation_types = []
        self.relation_patterns = self.config['relation_patterns']
        
        # Load ontology
        self.load_ontology(ontology_path)
        
        # Initialize LLM for complex relation extraction (only if enabled)
        if self.config['relation']['use_llm_extraction']:
            self.initialize_llm()
        else:
            print("✓ LLM extraction disabled - using pattern matching only")
    
    def load_ontology(self, ontology_path: str):
        """Load the ontology from JSON file."""
        try:
            with open(ontology_path, 'r', encoding='utf-8') as f:
                self.ontology = json.load(f)
            
            self.relation_types = self.ontology.get('relations', [])
            print(f"✓ Loaded ontology with {len(self.relation_types)} relation types")
            
        except Exception as e:
            print(f"✗ Error loading ontology: {e}")
            self.relation_types = []
    
    def initialize_llm(self):
        """Initialize LLM client for relation extraction."""
        try:
            self.llm = OpenRouterLLM()
            print("✓ LLM client initialized for relation extraction")
        except Exception as e:
            print(f"✗ Error initializing LLM: {e}")
            self.llm = None
    
    def extract_relations_pattern_based(self, text: str, entities: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """
        Extract relations using pattern matching with flexible entity matching.
        
        Args:
            text: Input text to extract relations from
            entities: Extracted entities organized by concept type
            
        Returns:
            List of extracted relations
        """
        relations = []
        
        # Create entity lookup for pattern matching
        entity_lookup = {}
        for concept_type, entity_list in entities.items():
            for entity in entity_list:
                entity_lookup[entity['text']] = entity
        
        # Extract relations using patterns
        for relation_type, patterns in self.relation_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    subject_text = match.group(1).strip()
                    object_text = match.group(2).strip()
                    
                    # More flexible entity matching
                    subject_entity = self._find_best_entity_match(subject_text, entity_lookup)
                    object_entity = self._find_best_entity_match(object_text, entity_lookup)
                    
                    # Allow relations even if entities aren't perfectly matched
                    confidence = self._calculate_relation_confidence(
                        subject_text, object_text, relation_type, pattern, text, subject_entity, object_entity
                    )
                    
                    if confidence >= self.config['relation']['relation_confidence_threshold']:
                        relation = {
                            'subject': subject_text,
                            'relation': relation_type,
                            'object': object_text,
                            'subject_type': subject_entity['concept_type'] if subject_entity else 'UNKNOWN',
                            'object_type': object_entity['concept_type'] if object_entity else 'UNKNOWN',
                            'confidence': confidence,
                            'extraction_method': 'pattern_based',
                            'start': match.start(),
                            'end': match.end()
                        }
                        relations.append(relation)
        
        return relations
    
    def _find_best_entity_match(self, text: str, entity_lookup: Dict[str, Any]) -> Any:
        """
        Find the best matching entity for a given text.
        
        Args:
            text: Text to match
            entity_lookup: Dictionary of entities
            
        Returns:
            Best matching entity or None
        """
        # Exact match
        if text in entity_lookup:
            return entity_lookup[text]
        
        # Partial match (text contains entity or entity contains text)
        for entity_text, entity in entity_lookup.items():
            if text.lower() in entity_text.lower() or entity_text.lower() in text.lower():
                return entity
        
        # Word overlap match
        text_words = set(text.lower().split())
        for entity_text, entity in entity_lookup.items():
            entity_words = set(entity_text.lower().split())
            if text_words & entity_words:  # If there's any word overlap
                return entity
        
        return None
    
    def _calculate_relation_confidence(self, subject: str, object_text: str, relation_type: str, pattern: str, text: str, subject_entity: Any = None, object_entity: Any = None) -> float:
        """
        Calculate confidence score for extracted relation.
        
        Args:
            subject: Subject entity text
            object_text: Object entity text
            relation_type: Type of relation
            pattern: Pattern that matched
            text: Full text context
            subject_entity: Matched subject entity (if any)
            object_entity: Matched object entity (if any)
            
        Returns:
            Confidence score between 0.0 and 1.0
        """
        confidence = 0.3  # Lower base confidence for more lenient matching
        
        # Increase confidence for specific relation types
        if relation_type in ['owns', 'regulates', 'pays', 'requires', 'includes']:
            confidence += 0.2
        
        # Increase confidence for entities with proper capitalization
        if subject[0].isupper() and object_text[0].isupper():
            confidence += 0.1
        
        # Increase confidence for longer entity names (more specific)
        if len(subject) > 3 and len(object_text) > 3:
            confidence += 0.1
        
        # Increase confidence if both entities are recognized
        if subject_entity and object_entity:
            confidence += 0.3
        elif subject_entity or object_entity:
            confidence += 0.1
        
        # Decrease confidence for very short entities
        if len(subject) < 2 or len(object_text) < 2:
            confidence -= 0.2
        
        # Decrease confidence for common words that are likely false positives
        common_words = ['the', 'and', 'or', 'to', 'of', 'in', 'for', 'with', 'by', 'on', 'at', 'from', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'must']
        if subject.lower() in common_words or object_text.lower() in common_words:
            confidence -= 0.3
        
        # Increase confidence for financial domain terms
        financial_terms = ['tax', 'income', 'expense', 'deduction', 'irs', 'business', 'financial', 'investment', 'bank', 'loan', 'profit', 'loss', 'revenue', 'cost', 'fee', 'charge', 'payment', 'dividend', 'interest', 'rate']
        if any(term in subject.lower() or term in object_text.lower() for term in financial_terms):
            confidence += 0.2
        
        return min(1.0, max(0.0, confidence))
    
    def extract_relations_llm(self, text: str, entities: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """
        Extract relations using LLM for complex cases.
        
        Args:
            text: Input text to extract relations from
            entities: Extracted entities organized by concept type
            
        Returns:
            List of extracted relations
        """
        if not self.llm:
            return []
        
        # Prepare entity context for LLM
        entity_context = []
        for concept_type, entity_list in entities.items():
            entity_names = [e['text'] for e in entity_list[:5]]  # Limit to 5 per type
            if entity_names:
                entity_context.append(f"{concept_type}: {', '.join(entity_names)}")
        
        system_prompt = """You are a financial relation extraction expert. Extract relationships between entities from the text.
        
        Given the entities and their types, find relationships between them.
        Return as JSON list of relation objects with: {"subject": "X", "relation": "Y", "object": "Z", "confidence": 0.0-1.0}
        
        Focus on the relation types from the ontology: """ + ', '.join(self.relation_types[:10]) + """
        
        IMPORTANT: Return ONLY a JSON list. No explanations, no markdown, no code blocks."""
        
        user_prompt = f"""Extract relationships between these entities in the text:

Entities: {'; '.join(entity_context)}

Text: {text[:2000]}

Return as JSON list of relation objects."""
        
        try:
            response = self.llm.simple_chat(user_prompt, system_prompt)
            
            # Parse JSON response
            json_text = self._extract_json_from_response(response)
            if json_text:
                relations_data = json.loads(json_text)
                relations = []
                for rel in relations_data:
                    if isinstance(rel, dict) and all(k in rel for k in ['subject', 'relation', 'object']):
                        rel['extraction_method'] = 'llm_extraction'
                        relations.append(rel)
                return relations
            else:
                return []
                
        except Exception as e:
            print(f"Error in LLM relation extraction: {e}")
            return []
    
    def _extract_json_from_response(self, response: str) -> str:
        """Extract JSON from LLM response that might be wrapped in markdown."""
        # Try to find JSON in markdown code blocks
        json_match = re.search(r'```(?:json)?\s*(\[.*?\])\s*```', response, re.DOTALL)
        if json_match:
            return json_match.group(1).strip()
        
        # Look for JSON without code blocks
        json_match = re.search(r'(\[.*?\])', response, re.DOTALL)
        if json_match:
            return json_match.group(1).strip()
        
        return None
    
    def extract_relations_hybrid(self, text: str, entities: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """
        Extract relations using hybrid approach: pattern matching first, LLM for complex cases.
        
        Args:
            text: Input text to extract relations from
            entities: Extracted entities organized by concept type
            
        Returns:
            List of extracted relations
        """
        all_relations = []
        
        # Step 1: Pattern-based extraction
        if self.config['relation']['use_pattern_matching']:
            pattern_relations = self.extract_relations_pattern_based(text, entities)
            all_relations.extend(pattern_relations)
        
        # Step 2: LLM extraction for complex cases
        if self.config['relation']['use_llm_extraction'] and self.llm:
            # Use LLM if we have few pattern-based relations or low confidence
            pattern_confidence = sum(r['confidence'] for r in all_relations) / max(1, len(all_relations))
            
            if len(all_relations) < 3 or pattern_confidence < 0.7:
                llm_relations = self.extract_relations_llm(text, entities)
                all_relations.extend(llm_relations)
        
        # Step 3: Post-process and deduplicate
        processed_relations = self._deduplicate_relations(all_relations)
        
        # Sort by confidence and limit number
        processed_relations.sort(key=lambda x: x['confidence'], reverse=True)
        max_relations = self.config['relation']['max_relations_per_doc']
        
        return processed_relations[:max_relations]
    
    def _deduplicate_relations(self, relations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Remove duplicate relations, keeping the one with highest confidence.
        
        Args:
            relations: List of relation dictionaries
            
        Returns:
            List of unique relations
        """
        seen = {}
        for relation in relations:
            key = (relation['subject'].lower(), relation['relation'], relation['object'].lower())
            if key not in seen or relation['confidence'] > seen[key]['confidence']:
                seen[key] = relation
        
        return list(seen.values())
    
    def extract_relations_from_batch(self, documents: List[str], entities_batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Extract relations from a batch of documents.
        
        Args:
            documents: List of document texts
            entities_batch: List of entity extraction results for each document
            
        Returns:
            List of relation extraction results for each document
        """
        results = []
        
        for i, (doc, entity_result) in enumerate(zip(documents, entities_batch)):
            if self.config['output']['verbose']:
                print(f"  Extracting relations from document {i+1}/{len(documents)}")
            
            entities = entity_result['entities']
            relations = self.extract_relations_hybrid(doc, entities)
            
            result = {
                'document_id': i,
                'text_length': len(doc),
                'relations': relations,
                'relation_count': len(relations),
                'relation_types_found': list(set(r['relation'] for r in relations))
            }
            
            results.append(result)
        
        return results


def main():
    """Test the relation extractor."""
    print("🔗 Testing Relation Extractor")
    print("=" * 40)
    
    # Initialize extractor
    extractor = RelationExtractor()
    
    # Test with sample text and entities
    sample_text = """
    Apple Inc. owns several subsidiaries and invests heavily in research and development.
    The Federal Reserve regulates monetary policy and affects interest rates.
    Goldman Sachs manages billions in assets and pays dividends to shareholders.
    The SEC oversees securities markets and protects investors from fraud.
    """
    
    # Mock entities for testing
    sample_entities = {
        'ORGANIZATION': [
            {'text': 'Apple Inc.', 'concept_type': 'ORGANIZATION', 'confidence': 0.9},
            {'text': 'Federal Reserve', 'concept_type': 'ORGANIZATION', 'confidence': 0.9},
            {'text': 'Goldman Sachs', 'concept_type': 'ORGANIZATION', 'confidence': 0.9},
            {'text': 'SEC', 'concept_type': 'ORGANIZATION', 'confidence': 0.9},
        ],
        'FINANCIAL_CONCEPT': [
            {'text': 'monetary policy', 'concept_type': 'FINANCIAL_CONCEPT', 'confidence': 0.8},
            {'text': 'interest rates', 'concept_type': 'FINANCIAL_CONCEPT', 'confidence': 0.8},
            {'text': 'dividends', 'concept_type': 'FINANCIAL_CONCEPT', 'confidence': 0.8},
        ]
    }
    
    print("Sample text:", sample_text[:100] + "...")
    
    # Extract relations
    relations = extractor.extract_relations_hybrid(sample_text, sample_entities)
    
    print(f"\nExtracted relations:")
    for relation in relations[:5]:  # Show first 5
        print(f"  {relation['subject']} --[{relation['relation']}]--> {relation['object']} (confidence: {relation['confidence']:.2f})")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Entity Extractor for CDR Dataset.
Extracts biomedical entities from CDR documents using rule-based patterns.
"""

import re
import json
import sys
import os
from typing import Dict, List, Set, Any, Tuple
import time

# Add parent directory to path to import LLM client
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openrouter_llm_interaction import OpenRouterLLM
from ie_config import get_config

class CDREntityExtractor:
    """
    Extracts biomedical entities from CDR documents.
    """
    
    def __init__(self, config: Dict = None):
        """
        Initialize the entity extractor.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or get_config()
        self.llm = OpenRouterLLM() if self.config['entity']['use_llm_fallback'] else None
        self.rule_patterns = self.config['rule_patterns']
        self.entity_config = self.config['entity']
        
        # Compile regex patterns for efficiency
        self.compiled_patterns = {}
        for entity_type, patterns in self.rule_patterns.items():
            self.compiled_patterns[entity_type] = [
                re.compile(pattern, re.IGNORECASE) for pattern in patterns
            ]
    
    def extract_entities_rule_based(self, text: str, doc_id: str) -> List[Dict]:
        """
        Extract entities using rule-based patterns.
        
        Args:
            text: Input text to extract entities from
            doc_id: Document ID
            
        Returns:
            List of extracted entities
        """
        entities = []
        text_lower = text.lower()
        
        for entity_type, patterns in self.compiled_patterns.items():
            for pattern in patterns:
                matches = pattern.finditer(text)
                for match in matches:
                    entity_text = match.group()
                    start_pos = match.start()
                    end_pos = match.end()
                    
                    # Skip if entity is too short or too long
                    if len(entity_text) < 3 or len(entity_text) > 100:
                        continue
                    
                    # Skip if entity is mostly numbers or special characters
                    if len(re.sub(r'[^a-zA-Z]', '', entity_text)) < 3:
                        continue
                    
                    # Calculate confidence based on pattern match quality
                    confidence = self.calculate_entity_confidence(entity_text, entity_type, text_lower)
                    
                    if confidence >= self.entity_config['confidence_threshold']:
                        entity = {
                            'text': entity_text,
                            'type': entity_type,
                            'start': start_pos,
                            'end': end_pos,
                            'confidence': confidence,
                            'doc_id': doc_id,
                            'extraction_method': 'rule_based'
                        }
                        entities.append(entity)
        
        # Remove duplicates and overlapping entities
        entities = self.remove_duplicate_entities(entities)
        
        # Limit number of entities per document
        max_entities = self.entity_config['max_entities_per_doc']
        if len(entities) > max_entities:
            # Sort by confidence and take top entities
            entities.sort(key=lambda x: x['confidence'], reverse=True)
            entities = entities[:max_entities]
        
        return entities
    
    def calculate_entity_confidence(self, entity_text: str, entity_type: str, text_lower: str) -> float:
        """
        Calculate confidence score for an extracted entity.
        
        Args:
            entity_text: The extracted entity text
            entity_type: The entity type
            text_lower: Lowercase version of the full text
            
        Returns:
            Confidence score between 0 and 1
        """
        confidence = 0.5  # Base confidence
        
        # Boost confidence for longer entities (more specific)
        if len(entity_text) > 10:
            confidence += 0.1
        if len(entity_text) > 20:
            confidence += 0.1
        
        # Boost confidence for entities with proper capitalization
        if entity_text[0].isupper() and any(c.islower() for c in entity_text[1:]):
            confidence += 0.1
        
        # Boost confidence for chemical entities with common suffixes
        if entity_type == 'CHEMICAL':
            chemical_suffixes = ['ine', 'ol', 'ide', 'ate', 'ium', 'one', 'ase', 'in', 'an', 'al']
            if any(entity_text.lower().endswith(suffix) for suffix in chemical_suffixes):
                confidence += 0.2
        
        # Boost confidence for disease entities with common suffixes
        if entity_type == 'DISEASE':
            disease_suffixes = ['itis', 'osis', 'emia', 'uria', 'oma', 'pathy', 'syndrome']
            if any(entity_text.lower().endswith(suffix) for suffix in disease_suffixes):
                confidence += 0.2
        
        # Boost confidence for entities that appear in context
        context_boost = self.check_entity_context(entity_text, text_lower, entity_type)
        confidence += context_boost
        
        return min(confidence, 1.0)  # Cap at 1.0
    
    def check_entity_context(self, entity_text: str, text_lower: str, entity_type: str) -> float:
        """
        Check if entity appears in appropriate context.
        
        Args:
            entity_text: The extracted entity text
            text_lower: Lowercase version of the full text
            text_lower: Lowercase version of the full text
            entity_type: The entity type
            
        Returns:
            Context boost score
        """
        boost = 0.0
        entity_lower = entity_text.lower()
        
        # Define context words for different entity types
        context_words = {
            'CHEMICAL': ['drug', 'medication', 'compound', 'substance', 'chemical', 'therapy', 'treatment'],
            'DISEASE': ['disease', 'disorder', 'condition', 'syndrome', 'illness', 'pathology', 'symptom'],
            'BIOLOGICAL_PROCESS': ['process', 'pathway', 'mechanism', 'function', 'activity', 'reaction'],
            'ORGAN': ['organ', 'tissue', 'structure', 'anatomy', 'body', 'system'],
            'CELL': ['cell', 'cellular', 'tissue', 'membrane', 'nucleus', 'cytoplasm'],
            'PROTEIN': ['protein', 'enzyme', 'receptor', 'antibody', 'hormone', 'molecule'],
            'GENE': ['gene', 'genetic', 'DNA', 'RNA', 'chromosome', 'genome'],
            'SYMPTOM': ['symptom', 'sign', 'manifestation', 'presentation', 'complaint'],
            'TREATMENT': ['treatment', 'therapy', 'intervention', 'procedure', 'surgery'],
            'DOSAGE': ['dose', 'dosage', 'concentration', 'amount', 'quantity', 'mg', 'ml']
        }
        
        # Check for context words near the entity
        if entity_type in context_words:
            for context_word in context_words[entity_type]:
                # Look for context word within 50 characters of the entity
                entity_pos = text_lower.find(entity_lower)
                if entity_pos != -1:
                    start = max(0, entity_pos - 50)
                    end = min(len(text_lower), entity_pos + len(entity_lower) + 50)
                    context_window = text_lower[start:end]
                    
                    if context_word in context_window:
                        boost += 0.1
        
        return min(boost, 0.3)  # Cap context boost at 0.3
    
    def remove_duplicate_entities(self, entities: List[Dict]) -> List[Dict]:
        """
        Remove duplicate and overlapping entities.
        
        Args:
            entities: List of extracted entities
            
        Returns:
            List of unique entities
        """
        if not entities:
            return entities
        
        # Sort entities by start position
        entities.sort(key=lambda x: x['start'])
        
        unique_entities = []
        for entity in entities:
            # Check for overlaps with existing entities
            overlaps = False
            for existing in unique_entities:
                if self.entities_overlap(entity, existing):
                    overlaps = True
                    # Keep the entity with higher confidence
                    if entity['confidence'] > existing['confidence']:
                        unique_entities.remove(existing)
                        unique_entities.append(entity)
                    break
            
            if not overlaps:
                unique_entities.append(entity)
        
        return unique_entities
    
    def entities_overlap(self, entity1: Dict, entity2: Dict) -> bool:
        """
        Check if two entities overlap.
        
        Args:
            entity1: First entity
            entity2: Second entity
            
        Returns:
            True if entities overlap
        """
        start1, end1 = entity1['start'], entity1['end']
        start2, end2 = entity2['start'], entity2['end']
        
        # Check for overlap
        return not (end1 <= start2 or end2 <= start1)
    
    def extract_entities_llm(self, text: str, doc_id: str) -> List[Dict]:
        """
        Extract entities using LLM fallback.
        
        Args:
            text: Input text to extract entities from
            doc_id: Document ID
            
        Returns:
            List of extracted entities
        """
        if not self.llm:
            return []
        
        prompt = f"""
Extract biomedical entities from the following text. Focus on chemicals, diseases, and their relationships.

Text: {text[:1000]}

Please identify and extract:
1. Chemical compounds, drugs, and pharmaceutical substances
2. Diseases, disorders, and medical conditions
3. Biological processes and mechanisms
4. Organs, tissues, and anatomical structures
5. Proteins, enzymes, and molecular entities
6. Genes and genetic elements
7. Symptoms and clinical manifestations
8. Treatments and therapies
9. Dosage information and administration routes

Return the results in JSON format:
{{
  "entities": [
    {{
      "text": "entity text",
      "type": "entity type",
      "start": start_position,
      "end": end_position,
      "confidence": 0.8
    }}
  ]
}}
"""
        
        try:
            response = self.llm.simple_chat(prompt)
            
            # Parse LLM response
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
            
            result = json.loads(json_str)
            entities = result.get('entities', [])
            
            # Add document ID and extraction method
            for entity in entities:
                entity['doc_id'] = doc_id
                entity['extraction_method'] = 'llm'
            
            return entities
            
        except Exception as e:
            print(f"✗ LLM entity extraction failed: {e}")
            return []
    
    def extract_entities(self, text: str, doc_id: str) -> List[Dict]:
        """
        Extract entities from text using the configured method.
        
        Args:
            text: Input text to extract entities from
            doc_id: Document ID
            
        Returns:
            List of extracted entities
        """
        if self.entity_config['use_rule_based']:
            entities = self.extract_entities_rule_based(text, doc_id)
            
            # Use LLM fallback if enabled and rule-based extraction yields few results
            if (self.entity_config['use_llm_fallback'] and 
                len(entities) < 5 and 
                len(text) > 100):
                llm_entities = self.extract_entities_llm(text, doc_id)
                entities.extend(llm_entities)
            
            return entities
        else:
            return self.extract_entities_llm(text, doc_id)
    
    def process_document(self, doc: Dict) -> List[Dict]:
        """
        Process a single document to extract entities.
        
        Args:
            doc: Document dictionary with title, abstract, etc.
            
        Returns:
            List of extracted entities
        """
        doc_id = doc.get('doc_id', 'unknown')
        
        # Combine title and abstract
        title = doc.get('title', '')
        abstract = doc.get('abstract', '')
        text = f"{title} {abstract}".strip()
        
        if not text:
            return []
        
        # Extract entities
        entities = self.extract_entities(text, doc_id)
        
        return entities
    
    def process_documents(self, documents: List[Dict]) -> List[Dict]:
        """
        Process multiple documents to extract entities.
        
        Args:
            documents: List of document dictionaries
            
        Returns:
            List of all extracted entities
        """
        all_entities = []
        total_docs = len(documents)
        
        print(f"🔍 Extracting entities from {total_docs} documents...")
        
        for i, doc in enumerate(documents):
            if i % 100 == 0:
                print(f"   Processing document {i+1}/{total_docs}")
            
            entities = self.process_document(doc)
            all_entities.extend(entities)
        
        print(f"✓ Extracted {len(all_entities)} entities from {total_docs} documents")
        
        return all_entities

def main():
    """Main function to test entity extraction."""
    print("🧬 CDR Entity Extraction Test")
    print("=" * 50)
    
    # Load sample data
    try:
        with open('cdr_processed.json', 'r', encoding='utf-8') as f:
            documents = json.load(f)
        
        # Test with first 5 documents
        test_docs = documents[:5]
        
        # Initialize extractor
        extractor = CDREntityExtractor()
        
        # Extract entities
        entities = extractor.process_documents(test_docs)
        
        # Print results
        print(f"\n📊 Entity Extraction Results:")
        print(f"   Documents processed: {len(test_docs)}")
        print(f"   Entities extracted: {len(entities)}")
        
        # Count by type
        entity_types = {}
        for entity in entities:
            entity_type = entity['type']
            entity_types[entity_type] = entity_types.get(entity_type, 0) + 1
        
        print(f"\n🏷️  Entity Types:")
        for entity_type, count in sorted(entity_types.items()):
            print(f"   • {entity_type}: {count}")
        
        # Show sample entities
        print(f"\n📄 Sample Entities:")
        for entity in entities[:10]:
            print(f"   • {entity['text']} ({entity['type']}) - {entity['confidence']:.2f}")
        
    except Exception as e:
        print(f"✗ Error: {e}")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Relation Extraction Module for DocRED Information Extraction (IE).
Uses pattern matching for general knowledge relations.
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

class DocREDRelationExtractor:
    """
    Efficient relation extractor for general knowledge using pattern matching.
    """
    
    def __init__(self, ontology_path: str = "general_ontology.json"):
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
            if os.path.exists(ontology_path):
                with open(ontology_path, 'r', encoding='utf-8') as f:
                    self.ontology = json.load(f)
                self.relation_types = self.ontology.get('relations', [])
                print(f"✓ Loaded ontology with {len(self.relation_types)} relation types")
            else:
                print(f"⚠️ Ontology file not found: {ontology_path}")
                # Use default relation types
                self.relation_types = [
                    "located_in", "founded_by", "works_for", "born_in", 
                    "died_in", "studied_at", "part_of", "related_to",
                    "caused_by", "happened_in"
                ]
        except Exception as e:
            print(f"✗ Error loading ontology: {e}")
            self.relation_types = []
    
    def initialize_llm(self):
        """Initialize LLM client for complex relation extraction."""
        try:
            self.llm = OpenRouterLLM()
            print("✓ LLM client initialized for relation extraction")
        except Exception as e:
            print(f"✗ LLM initialization failed: {e}")
            self.llm = None
    
    def extract_relations_pattern_matching(self, text: str, entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Extract relations using pattern matching.
        
        Args:
            text: Input text to extract relations from
            entities: List of extracted entities
            
        Returns:
            List of extracted relations with metadata
        """
        relations = []
        
        for relation_type, patterns in self.relation_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    head_text = match.group(1).strip()
                    tail_text = match.group(2).strip()
                    
                    # Find corresponding entities
                    head_entity = self.find_entity_by_text(entities, head_text)
                    tail_entity = self.find_entity_by_text(entities, tail_text)
                    
                    if head_entity and tail_entity:
                        relation = {
                            "head": head_entity["text"],
                            "tail": tail_entity["text"],
                            "relation": relation_type,
                            "head_type": head_entity["type"],
                            "tail_type": tail_entity["type"],
                            "confidence": 0.8,  # High confidence for pattern matching
                            "method": "pattern_matching",
                            "evidence": text[max(0, match.start()-50):match.end()+50]
                        }
                        
                        # Avoid duplicates
                        if not any(r["head"] == relation["head"] and 
                                  r["tail"] == relation["tail"] and 
                                  r["relation"] == relation["relation"] for r in relations):
                            relations.append(relation)
        
        return relations
    
    def find_entity_by_text(self, entities: List[Dict[str, Any]], text: str) -> Dict[str, Any]:
        """
        Find entity by text with fuzzy matching.
        
        Args:
            entities: List of entities
            text: Text to match
            
        Returns:
            Matching entity or None
        """
        # Exact match first
        for entity in entities:
            if entity["text"].lower() == text.lower():
                return entity
        
        # Partial match
        for entity in entities:
            if text.lower() in entity["text"].lower() or entity["text"].lower() in text.lower():
                return entity
        
        return None
    
    def extract_relations_llm(self, text: str, entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Extract relations using LLM (for complex cases).
        
        Args:
            text: Input text to extract relations from
            entities: List of extracted entities
            
        Returns:
            List of extracted relations with metadata
        """
        if not self.llm:
            return []
        
        # Create prompt for relation extraction
        entity_list = [f"{e['text']} ({e['type']})" for e in entities]
        relation_types_str = ", ".join(self.relation_types)
        
        prompt = f"""
Extract relations between entities in the following text.

Text: {text[:1000]}

Entities found: {', '.join(entity_list)}

Relation types to consider: {relation_types_str}

Please return a JSON list of relations in this format:
[
  {{"head": "entity1", "tail": "entity2", "relation": "relation_type"}}
]

Only extract clear, unambiguous relations. Be conservative and accurate.
"""
        
        try:
            response = self.llm.simple_chat(prompt)
            
            # Parse JSON response
            if "[" in response and "]" in response:
                json_start = response.find("[")
                json_end = response.rfind("]") + 1
                json_str = response[json_start:json_end]
                
                relations = json.loads(json_str)
                
                # Add metadata and validate entities
                valid_relations = []
                for relation in relations:
                    head_entity = self.find_entity_by_text(entities, relation["head"])
                    tail_entity = self.find_entity_by_text(entities, relation["tail"])
                    
                    if head_entity and tail_entity:
                        relation["head_type"] = head_entity["type"]
                        relation["tail_type"] = tail_entity["type"]
                        relation["confidence"] = 0.6  # Lower confidence for LLM
                        relation["method"] = "llm"
                        relation["evidence"] = text[:200]  # Use beginning of text as evidence
                        valid_relations.append(relation)
                
                return valid_relations
            else:
                return []
                
        except Exception as e:
            print(f"✗ LLM relation extraction failed: {e}")
            return []
    
    def extract_relations(self, text: str, entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Extract relations from text using hybrid approach.
        
        Args:
            text: Input text to extract relations from
            entities: List of extracted entities
            
        Returns:
            List of extracted relations with metadata
        """
        # Start with pattern matching
        relations = self.extract_relations_pattern_matching(text, entities)
        
        # Use LLM extraction if enabled and few relations found
        if (self.config['relation']['use_llm_extraction'] and 
            len(relations) < self.config['relation']['max_relations_per_doc'] * 0.3):
            
            llm_relations = self.extract_relations_llm(text, entities)
            
            # Merge relations, avoiding duplicates
            for llm_relation in llm_relations:
                if not any(r["head"] == llm_relation["head"] and 
                          r["tail"] == llm_relation["tail"] and 
                          r["relation"] == llm_relation["relation"] for r in relations):
                    relations.append(llm_relation)
        
        # Limit number of relations
        max_relations = self.config['relation']['max_relations_per_doc']
        if len(relations) > max_relations:
            # Sort by confidence and take top relations
            relations.sort(key=lambda x: x["confidence"], reverse=True)
            relations = relations[:max_relations]
        
        return relations
    
    def extract_relations_from_document(self, document: Dict[str, Any], entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Extract relations from a DocRED document.
        
        Args:
            document: DocRED document with 'sents' field
            entities: List of extracted entities from the document
            
        Returns:
            List of extracted relations
        """
        # Combine all sentences into text
        if 'sents' in document:
            text = " ".join([" ".join(sentence) for sentence in document['sents']])
        else:
            text = document.get('title', '')
        
        # Extract relations
        relations = self.extract_relations(text, entities)
        
        # Add document metadata
        for relation in relations:
            relation["document_id"] = document.get('title', 'unknown')
            relation["document_title"] = document.get('title', 'unknown')
        
        return relations

def main():
    """Test the relation extractor."""
    print("🧪 Testing DocRED Relation Extractor")
    print("=" * 50)
    
    # Initialize extractor
    extractor = DocREDRelationExtractor()
    
    # Test with sample text and entities
    sample_text = """
    Apple Inc. was founded by Steve Jobs in Cupertino, California in 1976. 
    The company is headquartered in the United States and has offices worldwide.
    Tim Cook is the current CEO of Apple.
    """
    
    sample_entities = [
        {"text": "Apple Inc.", "type": "ORGANIZATION", "start": 0, "end": 10},
        {"text": "Steve Jobs", "type": "PERSON", "start": 20, "end": 30},
        {"text": "Cupertino", "type": "LOCATION", "start": 35, "end": 45},
        {"text": "California", "type": "LOCATION", "start": 46, "end": 56},
        {"text": "Tim Cook", "type": "PERSON", "start": 100, "end": 108},
    ]
    
    print(f"📝 Sample text: {sample_text}")
    print(f"🔍 Sample entities: {[e['text'] for e in sample_entities]}")
    print("\n🔗 Extracting relations...")
    
    relations = extractor.extract_relations(sample_text, sample_entities)
    
    print(f"\n✓ Extracted {len(relations)} relations:")
    for relation in relations:
        print(f"   • {relation['head']} --[{relation['relation']}]--> {relation['tail']} (confidence: {relation['confidence']:.2f})")
    
    print("\n✅ Relation extraction test completed!")

if __name__ == "__main__":
    main()

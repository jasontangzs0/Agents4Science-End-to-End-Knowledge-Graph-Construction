#!/usr/bin/env python3
"""
Relation Extractor for CDR Dataset.
Extracts biomedical relations from CDR documents using pattern matching.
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

class CDRRelationExtractor:
    """
    Extracts biomedical relations from CDR documents.
    """
    
    def __init__(self, config: Dict = None):
        """
        Initialize the relation extractor.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or get_config()
        self.llm = OpenRouterLLM() if self.config['relation']['use_llm_extraction'] else None
        self.relation_patterns = self.config['relation_patterns']
        self.relation_config = self.config['relation']
        
        # Compile regex patterns for efficiency
        self.compiled_patterns = {}
        for relation_type, patterns in self.relation_patterns.items():
            self.compiled_patterns[relation_type] = [
                re.compile(pattern, re.IGNORECASE) for pattern in patterns
            ]
    
    def extract_relations_pattern_based(self, text: str, entities: List[Dict], doc_id: str) -> List[Dict]:
        """
        Extract relations using pattern matching.
        
        Args:
            text: Input text to extract relations from
            entities: List of extracted entities
            doc_id: Document ID
            
        Returns:
            List of extracted relations
        """
        relations = []
        text_lower = text.lower()
        
        # Create entity lookup for efficient matching
        entity_lookup = {}
        for entity in entities:
            entity_text = entity['text'].lower()
            if entity_text not in entity_lookup:
                entity_lookup[entity_text] = []
            entity_lookup[entity_text].append(entity)
        
        # Extract relations using patterns
        for relation_type, patterns in self.compiled_patterns.items():
            for pattern in patterns:
                matches = pattern.finditer(text)
                for match in matches:
                    # Extract potential entity mentions from the match
                    potential_entities = self.extract_entities_from_match(match, entity_lookup, text_lower)
                    
                    if len(potential_entities) >= 2:
                        # Create relations between entities
                        for i in range(len(potential_entities)):
                            for j in range(i + 1, len(potential_entities)):
                                entity1 = potential_entities[i]
                                entity2 = potential_entities[j]
                                
                                # Calculate confidence
                                confidence = self.calculate_relation_confidence(
                                    entity1, entity2, relation_type, text_lower, match
                                )
                                
                                if confidence >= self.relation_config['relation_confidence_threshold']:
                                    relation = {
                                        'head': entity1['text'],
                                        'tail': entity2['text'],
                                        'relation': relation_type,
                                        'confidence': confidence,
                                        'doc_id': doc_id,
                                        'head_entity': entity1,
                                        'tail_entity': entity2,
                                        'extraction_method': 'pattern_based',
                                        'context': match.group()
                                    }
                                    relations.append(relation)
        
        # Remove duplicate relations
        relations = self.remove_duplicate_relations(relations)
        
        # Limit number of relations per document
        max_relations = self.relation_config['max_relations_per_doc']
        if len(relations) > max_relations:
            # Sort by confidence and take top relations
            relations.sort(key=lambda x: x['confidence'], reverse=True)
            relations = relations[:max_relations]
        
        return relations
    
    def extract_entities_from_match(self, match: re.Match, entity_lookup: Dict, text_lower: str) -> List[Dict]:
        """
        Extract entities that appear in the relation match.
        
        Args:
            match: Regex match object
            entity_lookup: Dictionary mapping entity text to entities
            text_lower: Lowercase version of the full text
            
        Returns:
            List of entities found in the match
        """
        entities = []
        match_text = match.group().lower()
        match_start = match.start()
        match_end = match.end()
        
        # Look for entities in the match text
        for entity_text, entity_list in entity_lookup.items():
            if entity_text in match_text:
                # Find the best matching entity (closest to match position)
                best_entity = None
                min_distance = float('inf')
                
                for entity in entity_list:
                    entity_start = entity['start']
                    entity_end = entity['end']
                    
                    # Check if entity is within or near the match
                    if (entity_start >= match_start - 50 and entity_end <= match_end + 50):
                        distance = abs(entity_start - match_start)
                        if distance < min_distance:
                            min_distance = distance
                            best_entity = entity
                
                if best_entity:
                    entities.append(best_entity)
        
        return entities
    
    def calculate_relation_confidence(self, entity1: Dict, entity2: Dict, relation_type: str, 
                                    text_lower: str, match: re.Match) -> float:
        """
        Calculate confidence score for an extracted relation.
        
        Args:
            entity1: First entity
            entity2: Second entity
            relation_type: Type of relation
            text_lower: Lowercase version of the full text
            match: Regex match object
            
        Returns:
            Confidence score between 0 and 1
        """
        confidence = 0.5  # Base confidence
        
        # Boost confidence for high-quality entities
        confidence += (entity1['confidence'] + entity2['confidence']) * 0.2
        
        # Boost confidence for specific relation types
        high_confidence_relations = ['causes', 'treats', 'prevents', 'induces', 'inhibits']
        if relation_type in high_confidence_relations:
            confidence += 0.1
        
        # Boost confidence for chemical-disease relations (CDR focus)
        if ((entity1['type'] == 'CHEMICAL' and entity2['type'] == 'DISEASE') or
            (entity1['type'] == 'DISEASE' and entity2['type'] == 'CHEMICAL')):
            confidence += 0.2
        
        # Boost confidence for relations with good context
        context_boost = self.check_relation_context(entity1, entity2, relation_type, text_lower, match)
        confidence += context_boost
        
        return min(confidence, 1.0)  # Cap at 1.0
    
    def check_relation_context(self, entity1: Dict, entity2: Dict, relation_type: str, 
                             text_lower: str, match: re.Match) -> float:
        """
        Check if relation appears in appropriate context.
        
        Args:
            entity1: First entity
            entity2: Second entity
            relation_type: Type of relation
            text_lower: Lowercase version of the full text
            match: Regex match object
            
        Returns:
            Context boost score
        """
        boost = 0.0
        
        # Define context words for different relation types
        context_words = {
            'causes': ['cause', 'lead', 'result', 'induce', 'trigger', 'produce'],
            'treats': ['treat', 'therapy', 'cure', 'heal', 'relieve', 'manage'],
            'prevents': ['prevent', 'protect', 'avoid', 'reduce risk', 'prophylaxis'],
            'induces': ['induce', 'stimulate', 'activate', 'promote', 'enhance'],
            'inhibits': ['inhibit', 'block', 'suppress', 'reduce', 'decrease'],
            'binds_to': ['bind', 'interact', 'associate', 'complex', 'attach'],
            'metabolizes': ['metabolize', 'break down', 'degrade', 'convert', 'process'],
            'interacts_with': ['interact', 'combine', 'work with', 'cooperate', 'synergize'],
            'contraindicated_with': ['contraindicate', 'incompatible', 'should not', 'avoid'],
            'side_effect_of': ['side effect', 'adverse effect', 'complication', 'toxicity'],
            'therapeutic_effect_of': ['therapeutic', 'beneficial', 'positive effect', 'improve'],
            'mechanism_of_action': ['mechanism', 'works by', 'acts through', 'mode of action'],
            'targets': ['target', 'acts on', 'affects', 'influences', 'modulates'],
            'expressed_in': ['expressed', 'found in', 'present in', 'located in'],
            'located_in': ['located', 'situated', 'positioned', 'found in'],
            'part_of': ['part of', 'component of', 'element of', 'member of'],
            'regulates': ['regulate', 'control', 'modulate', 'influence'],
            'modulates': ['modulate', 'influence', 'affect', 'alter']
        }
        
        # Check for context words in the match
        match_text = match.group().lower()
        if relation_type in context_words:
            for context_word in context_words[relation_type]:
                if context_word in match_text:
                    boost += 0.1
        
        # Boost for biomedical context
        biomedical_words = ['patient', 'clinical', 'study', 'research', 'medical', 'pharmaceutical', 'therapeutic']
        for word in biomedical_words:
            if word in match_text:
                boost += 0.05
        
        return min(boost, 0.3)  # Cap context boost at 0.3
    
    def remove_duplicate_relations(self, relations: List[Dict]) -> List[Dict]:
        """
        Remove duplicate relations.
        
        Args:
            relations: List of extracted relations
            
        Returns:
            List of unique relations
        """
        if not relations:
            return relations
        
        unique_relations = []
        seen_relations = set()
        
        for relation in relations:
            # Create a key for the relation
            key = (relation['head'], relation['tail'], relation['relation'])
            reverse_key = (relation['tail'], relation['head'], relation['relation'])
            
            # Check if we've seen this relation before
            if key not in seen_relations and reverse_key not in seen_relations:
                unique_relations.append(relation)
                seen_relations.add(key)
                seen_relations.add(reverse_key)
            else:
                # If we've seen it, keep the one with higher confidence
                for i, existing in enumerate(unique_relations):
                    existing_key = (existing['head'], existing['tail'], existing['relation'])
                    existing_reverse_key = (existing['tail'], existing['head'], existing['relation'])
                    
                    if key == existing_key or key == existing_reverse_key:
                        if relation['confidence'] > existing['confidence']:
                            unique_relations[i] = relation
                        break
        
        return unique_relations
    
    def extract_relations_llm(self, text: str, entities: List[Dict], doc_id: str) -> List[Dict]:
        """
        Extract relations using LLM.
        
        Args:
            text: Input text to extract relations from
            entities: List of extracted entities
            doc_id: Document ID
            
        Returns:
            List of extracted relations
        """
        if not self.llm:
            return []
        
        # Prepare entity information for LLM
        entity_info = []
        for entity in entities[:20]:  # Limit to first 20 entities
            entity_info.append(f"- {entity['text']} ({entity['type']})")
        
        entity_text = "\n".join(entity_info)
        
        prompt = f"""
Extract biomedical relations from the following text. Focus on relationships between chemicals, diseases, and other biomedical entities.

Text: {text[:1000]}

Entities found:
{entity_text}

Please identify relationships such as:
- Chemical causes disease
- Chemical treats disease
- Chemical prevents disease
- Chemical induces effects
- Chemical inhibits processes
- Drug interactions
- Side effects
- Therapeutic effects
- Mechanisms of action

Return the results in JSON format:
{{
  "relations": [
    {{
      "head": "entity1",
      "tail": "entity2",
      "relation": "relation_type",
      "confidence": 0.8,
      "context": "text context"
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
            relations = result.get('relations', [])
            
            # Add document ID and extraction method
            for relation in relations:
                relation['doc_id'] = doc_id
                relation['extraction_method'] = 'llm'
            
            return relations
            
        except Exception as e:
            print(f"✗ LLM relation extraction failed: {e}")
            return []
    
    def extract_relations(self, text: str, entities: List[Dict], doc_id: str) -> List[Dict]:
        """
        Extract relations from text using the configured method.
        
        Args:
            text: Input text to extract relations from
            entities: List of extracted entities
            doc_id: Document ID
            
        Returns:
            List of extracted relations
        """
        if self.relation_config['use_pattern_matching']:
            relations = self.extract_relations_pattern_based(text, entities, doc_id)
            
            # Use LLM extraction if enabled and pattern-based extraction yields few results
            if (self.relation_config['use_llm_extraction'] and 
                len(relations) < 3 and 
                len(entities) >= 2):
                llm_relations = self.extract_relations_llm(text, entities, doc_id)
                relations.extend(llm_relations)
            
            return relations
        else:
            return self.extract_relations_llm(text, entities, doc_id)
    
    def process_document(self, doc: Dict, entities: List[Dict]) -> List[Dict]:
        """
        Process a single document to extract relations.
        
        Args:
            doc: Document dictionary with title, abstract, etc.
            entities: List of entities extracted from the document
            
        Returns:
            List of extracted relations
        """
        doc_id = doc.get('doc_id', 'unknown')
        
        # Combine title and abstract
        title = doc.get('title', '')
        abstract = doc.get('abstract', '')
        text = f"{title} {abstract}".strip()
        
        if not text or len(entities) < 2:
            return []
        
        # Extract relations
        relations = self.extract_relations(text, entities, doc_id)
        
        return relations
    
    def process_documents(self, documents: List[Dict], all_entities: List[Dict]) -> List[Dict]:
        """
        Process multiple documents to extract relations.
        
        Args:
            documents: List of document dictionaries
            all_entities: List of all extracted entities
            
        Returns:
            List of all extracted relations
        """
        all_relations = []
        total_docs = len(documents)
        
        print(f"🔗 Extracting relations from {total_docs} documents...")
        
        # Group entities by document
        entities_by_doc = {}
        for entity in all_entities:
            doc_id = entity['doc_id']
            if doc_id not in entities_by_doc:
                entities_by_doc[doc_id] = []
            entities_by_doc[doc_id].append(entity)
        
        for i, doc in enumerate(documents):
            if i % 100 == 0:
                print(f"   Processing document {i+1}/{total_docs}")
            
            doc_id = doc.get('doc_id', 'unknown')
            doc_entities = entities_by_doc.get(doc_id, [])
            
            relations = self.process_document(doc, doc_entities)
            all_relations.extend(relations)
        
        print(f"✓ Extracted {len(all_relations)} relations from {total_docs} documents")
        
        return all_relations

def main():
    """Main function to test relation extraction."""
    print("🔗 CDR Relation Extraction Test")
    print("=" * 50)
    
    # Load sample data
    try:
        with open('cdr_processed.json', 'r', encoding='utf-8') as f:
            documents = json.load(f)
        
        # Test with first 5 documents
        test_docs = documents[:5]
        
        # Initialize extractors
        from entity_extractor import CDREntityExtractor
        entity_extractor = CDREntityExtractor()
        relation_extractor = CDRRelationExtractor()
        
        # Extract entities first
        entities = entity_extractor.process_documents(test_docs)
        
        # Extract relations
        relations = relation_extractor.process_documents(test_docs, entities)
        
        # Print results
        print(f"\n📊 Relation Extraction Results:")
        print(f"   Documents processed: {len(test_docs)}")
        print(f"   Entities extracted: {len(entities)}")
        print(f"   Relations extracted: {len(relations)}")
        
        # Count by type
        relation_types = {}
        for relation in relations:
            relation_type = relation['relation']
            relation_types[relation_type] = relation_types.get(relation_type, 0) + 1
        
        print(f"\n🔗 Relation Types:")
        for relation_type, count in sorted(relation_types.items()):
            print(f"   • {relation_type}: {count}")
        
        # Show sample relations
        print(f"\n📄 Sample Relations:")
        for relation in relations[:10]:
            print(f"   • {relation['head']} --{relation['relation']}--> {relation['tail']} ({relation['confidence']:.2f})")
        
    except Exception as e:
        print(f"✗ Error: {e}")

if __name__ == "__main__":
    main()

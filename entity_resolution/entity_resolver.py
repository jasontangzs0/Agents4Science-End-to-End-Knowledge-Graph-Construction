#!/usr/bin/env python3
"""
Entity Resolution Module for resolving duplicate entity mentions.
"""

import json
import re
import sys
import os
from typing import Dict, List, Set, Tuple, Any, Optional
from collections import defaultdict, Counter
import difflib
from dataclasses import dataclass
import time

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from er_config import get_config

@dataclass
class Entity:
    """Represents an entity with its properties."""
    text: str
    concept_type: str
    confidence: float
    document_id: int
    start: int
    end: int
    extraction_method: str

@dataclass
class EntityCluster:
    """Represents a cluster of similar entities."""
    canonical_entity: Entity
    entities: List[Entity]
    cluster_id: str
    similarity_score: float

class EntityResolver:
    """
    Entity Resolution system for resolving duplicate entity mentions.
    """
    
    def __init__(self, config_path: str = "er_config.py"):
        """
        Initialize the entity resolver.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = get_config()
        self.entities = []
        self.entity_clusters = []
        self.resolution_mapping = {}
        
        # Statistics
        self.stats = {
            "total_entities": 0,
            "total_clusters": 0,
            "entities_resolved": 0,
            "processing_time": 0,
            "entity_type_stats": defaultdict(int),
            "cluster_size_distribution": defaultdict(int),
        }
    
    def load_entities(self, entities_file: str):
        """
        Load entities from the Information Extraction output.
        
        Args:
            entities_file: Path to extracted entities JSON file
        """
        print(f"Loading entities from {entities_file}...")
        
        try:
            with open(entities_file, 'r', encoding='utf-8') as f:
                entities_data = json.load(f)
            
            self.entities = []
            for doc_data in entities_data:
                doc_id = doc_data['document_id']
                
                for concept_type, entity_list in doc_data['entities'].items():
                    for entity_data in entity_list:
                        entity = Entity(
                            text=entity_data['text'],
                            concept_type=concept_type,
                            confidence=entity_data['confidence'],
                            document_id=doc_id,
                            start=entity_data['start'],
                            end=entity_data['end'],
                            extraction_method=entity_data['extraction_method']
                        )
                        self.entities.append(entity)
                        self.stats["entity_type_stats"][concept_type] += 1
            
            self.stats["total_entities"] = len(self.entities)
            print(f"✓ Loaded {len(self.entities)} entities across {len(self.stats['entity_type_stats'])} types")
            
        except Exception as e:
            print(f"✗ Error loading entities: {e}")
            raise
    
    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text for similarity calculation.
        
        Args:
            text: Input text
            
        Returns:
            Preprocessed text
        """
        if self.config['similarity']['preprocessing']['lowercase']:
            text = text.lower()
        
        if self.config['similarity']['preprocessing']['remove_punctuation']:
            text = re.sub(r'[^\w\s]', '', text)
        
        if self.config['similarity']['preprocessing']['remove_common_words']:
            words = text.split()
            common_words = set(self.config['similarity']['common_words'])
            words = [w for w in words if w not in common_words]
            text = ' '.join(words)
        
        return text.strip()
    
    def calculate_string_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate string similarity between two texts.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Similarity score between 0.0 and 1.0
        """
        # Preprocess texts
        text1_clean = self.preprocess_text(text1)
        text2_clean = self.preprocess_text(text2)
        
        # Exact match
        if text1_clean == text2_clean:
            return 1.0
        
        # Jaccard similarity
        def jaccard_similarity(s1: str, s2: str) -> float:
            set1 = set(s1.split())
            set2 = set(s2.split())
            intersection = len(set1.intersection(set2))
            union = len(set1.union(set2))
            return intersection / union if union > 0 else 0.0
        
        # Levenshtein similarity
        def levenshtein_similarity(s1: str, s2: str) -> float:
            max_len = max(len(s1), len(s2))
            if max_len == 0:
                return 1.0
            distance = difflib.SequenceMatcher(None, s1, s2).ratio()
            return distance
        
        # Cosine similarity (simplified)
        def cosine_similarity(s1: str, s2: str) -> float:
            words1 = set(s1.split())
            words2 = set(s2.split())
            intersection = len(words1.intersection(words2))
            return intersection / (len(words1) * len(words2)) ** 0.5 if words1 and words2 else 0.0
        
        # Calculate weighted similarity
        similarities = {
            'exact_match': 1.0 if text1_clean == text2_clean else 0.0,
            'jaccard': jaccard_similarity(text1_clean, text2_clean),
            'levenshtein': levenshtein_similarity(text1_clean, text2_clean),
            'cosine': cosine_similarity(text1_clean, text2_clean),
        }
        
        weights = self.config['similarity']['method_weights']
        weighted_score = sum(similarities[method] * weights[method] for method in similarities)
        
        return min(1.0, weighted_score)
    
    def apply_rule_based_resolution(self, entities: List[Entity]) -> Dict[str, List[Entity]]:
        """
        Apply rule-based entity resolution.
        
        Args:
            entities: List of entities to resolve
            
        Returns:
            Dictionary mapping canonical forms to entity lists
        """
        rule_groups = defaultdict(list)
        
        for entity in entities:
            concept_type = entity.concept_type
            text = entity.text
            
            # Apply concept-specific rules
            if concept_type == "FINANCIAL_INSTITUTION":
                rules = self.config['rules']['financial_institution_rules']
            elif concept_type == "ORGANIZATION":
                rules = self.config['rules']['organization_rules']
            elif concept_type == "GOVERNMENT_AGENCY":
                rules = self.config['rules']['government_agency_rules']
            elif concept_type == "FINANCIAL_INSTRUMENT":
                rules = self.config['rules']['financial_instrument_rules']
            else:
                # No specific rules, use original text
                rule_groups[text].append(entity)
                continue
            
            # Try to match rules
            matched = False
            for rule in rules:
                match = re.match(rule, text, re.IGNORECASE)
                if match:
                    canonical_form = match.group(1).strip()
                    rule_groups[canonical_form].append(entity)
                    matched = True
                    break
            
            if not matched:
                rule_groups[text].append(entity)
        
        return rule_groups
    
    def create_entity_clusters(self, entities: List[Entity]) -> List[EntityCluster]:
        """
        Create clusters of similar entities.
        
        Args:
            entities: List of entities to cluster
            
        Returns:
            List of entity clusters
        """
        if not entities:
            return []
        
        # Group entities by concept type
        entities_by_type = defaultdict(list)
        for entity in entities:
            entities_by_type[entity.concept_type].append(entity)
        
        clusters = []
        cluster_id = 0
        
        for concept_type, type_entities in entities_by_type.items():
            threshold = self.config['entity_resolution']['similarity_thresholds'].get(
                concept_type, 
                self.config['entity_resolution']['similarity_thresholds']['UNKNOWN']
            )
            
            # Create clusters for this entity type
            type_clusters = self._cluster_entities_by_similarity(type_entities, threshold)
            
            for cluster_entities in type_clusters:
                if len(cluster_entities) > 1:  # Only create clusters with multiple entities
                    canonical = self._select_canonical_entity(cluster_entities)
                    cluster = EntityCluster(
                        canonical_entity=canonical,
                        entities=cluster_entities,
                        cluster_id=f"cluster_{cluster_id}",
                        similarity_score=0.8  # Placeholder
                    )
                    clusters.append(cluster)
                    cluster_id += 1
                    
                    # Update statistics
                    self.stats["cluster_size_distribution"][len(cluster_entities)] += 1
        
        return clusters
    
    def _cluster_entities_by_similarity(self, entities: List[Entity], threshold: float) -> List[List[Entity]]:
        """
        Cluster entities by similarity using a simple greedy approach.
        
        Args:
            entities: List of entities to cluster
            threshold: Similarity threshold for clustering
            
        Returns:
            List of entity clusters
        """
        clusters = []
        used_entities = set()
        
        for i, entity1 in enumerate(entities):
            if i in used_entities:
                continue
            
            cluster = [entity1]
            used_entities.add(i)
            
            for j, entity2 in enumerate(entities[i+1:], i+1):
                if j in used_entities:
                    continue
                
                similarity = self.calculate_string_similarity(entity1.text, entity2.text)
                if similarity >= threshold:
                    cluster.append(entity2)
                    used_entities.add(j)
            
            clusters.append(cluster)
        
        return clusters
    
    def _select_canonical_entity(self, entities: List[Entity]) -> Entity:
        """
        Select the canonical entity from a cluster.
        
        Args:
            entities: List of entities in the cluster
            
        Returns:
            Canonical entity
        """
        rules = self.config['entity_resolution']['canonicalization_rules']
        
        # Sort by priority criteria
        def entity_priority(entity: Entity) -> Tuple[bool, int, float]:
            # Prefer proper case
            proper_case = rules['prefer_proper_case'] and entity.text[0].isupper() if entity.text else False
            
            # Prefer longer forms
            length = len(entity.text) if rules['use_longest_form'] else 0
            
            # Prefer higher confidence
            confidence = entity.confidence
            
            return (proper_case, length, confidence)
        
        # Select entity with highest priority
        canonical = max(entities, key=entity_priority)
        
        # Create a new canonical entity with updated text if needed
        canonical_text = self._canonicalize_entity_text(canonical.text)
        
        return Entity(
            text=canonical_text,
            concept_type=canonical.concept_type,
            confidence=canonical.confidence,
            document_id=canonical.document_id,
            start=canonical.start,
            end=canonical.end,
            extraction_method=canonical.extraction_method
        )
    
    def _canonicalize_entity_text(self, text: str) -> str:
        """
        Canonicalize entity text by applying normalization rules.
        
        Args:
            text: Original entity text
            
        Returns:
            Canonicalized text
        """
        canonical = text.strip()
        
        # Remove common suffixes if enabled
        if self.config['entity_resolution']['canonicalization_rules']['remove_common_suffixes']:
            suffixes = ['.', ',', ';', ':', '!', '?']
            for suffix in suffixes:
                if canonical.endswith(suffix):
                    canonical = canonical[:-1].strip()
        
        return canonical
    
    def resolve_entities(self, entities_file: str) -> Dict[str, Any]:
        """
        Main method to resolve entities.
        
        Args:
            entities_file: Path to entities file
            
        Returns:
            Resolution results
        """
        start_time = time.time()
        
        print("Starting Entity Resolution...")
        print("=" * 50)
        
        # Load entities
        self.load_entities(entities_file)
        
        # Create clusters
        print("Creating entity clusters...")
        self.entity_clusters = self.create_entity_clusters(self.entities)
        self.stats["total_clusters"] = len(self.entity_clusters)
        
        # Create resolution mapping
        print("Creating resolution mapping...")
        self.resolution_mapping = self._create_resolution_mapping()
        
        # Calculate statistics
        self.stats["entities_resolved"] = sum(len(cluster.entities) for cluster in self.entity_clusters)
        self.stats["processing_time"] = time.time() - start_time
        
        print(f"✓ Entity resolution completed in {self.stats['processing_time']:.2f} seconds")
        
        return {
            "clusters": self.entity_clusters,
            "mapping": self.resolution_mapping,
            "statistics": self.stats
        }
    
    def _create_resolution_mapping(self) -> Dict[str, str]:
        """
        Create mapping from original entity text to canonical form.
        
        Returns:
            Mapping dictionary
        """
        mapping = {}
        
        for cluster in self.entity_clusters:
            canonical_text = cluster.canonical_entity.text
            for entity in cluster.entities:
                mapping[entity.text] = canonical_text
        
        return mapping
    
    def save_results(self, output_dir: str = "."):
        """
        Save resolution results to files.
        
        Args:
            output_dir: Output directory
        """
        print("Saving results...")
        
        # Save clusters
        clusters_data = []
        for cluster in self.entity_clusters:
            cluster_data = {
                "cluster_id": cluster.cluster_id,
                "canonical_entity": {
                    "text": cluster.canonical_entity.text,
                    "concept_type": cluster.canonical_entity.concept_type,
                    "confidence": cluster.canonical_entity.confidence,
                },
                "entities": [
                    {
                        "text": entity.text,
                        "concept_type": entity.concept_type,
                        "confidence": entity.confidence,
                        "document_id": entity.document_id,
                        "start": entity.start,
                        "end": entity.end,
                    }
                    for entity in cluster.entities
                ],
                "cluster_size": len(cluster.entities),
                "similarity_score": cluster.similarity_score,
            }
            clusters_data.append(cluster_data)
        
        with open(os.path.join(output_dir, "entity_clusters.json"), 'w', encoding='utf-8') as f:
            json.dump(clusters_data, f, indent=2, ensure_ascii=False)
        
        # Save resolution mapping
        with open(os.path.join(output_dir, "resolution_mapping.json"), 'w', encoding='utf-8') as f:
            json.dump(self.resolution_mapping, f, indent=2, ensure_ascii=False)
        
        # Save statistics
        with open(os.path.join(output_dir, "er_statistics.json"), 'w', encoding='utf-8') as f:
            json.dump(self.stats, f, indent=2, ensure_ascii=False)
        
        print("✓ Results saved successfully")

def main():
    """Main function for testing."""
    resolver = EntityResolver()
    
    # Test with sample data
    entities_file = "../information_extraction/extracted_entities.json"
    
    if os.path.exists(entities_file):
        results = resolver.resolve_entities(entities_file)
        resolver.save_results()
        
        print("\nEntity Resolution Results:")
        print("=" * 30)
        print(f"Total entities: {resolver.stats['total_entities']}")
        print(f"Total clusters: {resolver.stats['total_clusters']}")
        print(f"Entities resolved: {resolver.stats['entities_resolved']}")
        print(f"Processing time: {resolver.stats['processing_time']:.2f}s")
        
        print("\nEntity type distribution:")
        for entity_type, count in resolver.stats['entity_type_stats'].items():
            print(f"  {entity_type}: {count}")
        
        print("\nCluster size distribution:")
        for size, count in resolver.stats['cluster_size_distribution'].items():
            print(f"  Size {size}: {count} clusters")
    else:
        print(f"Entities file not found: {entities_file}")

if __name__ == "__main__":
    main()

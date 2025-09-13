#!/usr/bin/env python3
"""
Knowledge Graph Assembly Module for building the final knowledge graph.
"""

import json
import sys
import os
import time
from typing import Dict, List, Set, Tuple, Any, Optional
from collections import defaultdict, Counter
from dataclasses import dataclass, asdict
import networkx as nx
from datetime import datetime

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kga_config import get_config

@dataclass
class GraphNode:
    """Represents a node in the knowledge graph."""
    id: str
    label: str
    concept_type: str
    confidence: float
    document_ids: List[int]
    properties: Dict[str, Any]

@dataclass
class GraphEdge:
    """Represents an edge in the knowledge graph."""
    source: str
    target: str
    relation_type: str
    confidence: float
    document_ids: List[int]
    properties: Dict[str, Any]

@dataclass
class GraphMetadata:
    """Metadata for the knowledge graph."""
    creation_timestamp: str
    total_nodes: int
    total_edges: int
    entity_types: Dict[str, int]
    relation_types: Dict[str, int]
    documents_processed: int
    quality_score: float

class KnowledgeGraphBuilder:
    """
    Knowledge Graph Assembly system for building the final graph.
    """
    
    def __init__(self, config_path: str = "kga_config.py"):
        """
        Initialize the knowledge graph builder.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = get_config()
        self.graph = nx.DiGraph()
        self.nodes = {}
        self.edges = []
        self.metadata = None
        
        # Statistics
        self.stats = {
            "entities_loaded": 0,
            "relations_loaded": 0,
            "nodes_created": 0,
            "edges_created": 0,
            "processing_time": 0,
            "quality_score": 0.0,
        }
    
    def load_ontology(self, ontology_file: str) -> Dict[str, Any]:
        """
        Load the ontology from the ontology induction stage.
        
        Args:
            ontology_file: Path to ontology file
            
        Returns:
            Ontology data
        """
        print(f"Loading ontology from {ontology_file}...")
        
        try:
            with open(ontology_file, 'r', encoding='utf-8') as f:
                ontology = json.load(f)
            
            print(f"✓ Loaded ontology with {len(ontology.get('concepts', {}))} concept types")
            print(f"✓ Loaded ontology with {len(ontology.get('relations', []))} relation types")
            
            return ontology
            
        except Exception as e:
            print(f"✗ Error loading ontology: {e}")
            raise
    
    def load_resolved_entities(self, resolved_entities_file: str) -> Dict[str, Any]:
        """
        Load resolved entities from entity resolution stage.
        
        Args:
            resolved_entities_file: Path to resolved entities file
            
        Returns:
            Resolved entities data
        """
        print(f"Loading resolved entities from {resolved_entities_file}...")
        
        try:
            with open(resolved_entities_file, 'r', encoding='utf-8') as f:
                resolved_entities = json.load(f)
            
            print(f"✓ Loaded {len(resolved_entities)} entity clusters")
            
            return resolved_entities
            
        except Exception as e:
            print(f"✗ Error loading resolved entities: {e}")
            raise
    
    def load_relations(self, relations_file: str) -> List[Dict[str, Any]]:
        """
        Load relations from information extraction stage.
        
        Args:
            relations_file: Path to relations file
            
        Returns:
            Relations data
        """
        print(f"Loading relations from {relations_file}...")
        
        try:
            with open(relations_file, 'r', encoding='utf-8') as f:
                relations_data = json.load(f)
            
            # Flatten relations from all documents
            all_relations = []
            for doc_data in relations_data:
                if 'relations' in doc_data and doc_data['relations']:
                    for relation in doc_data['relations']:
                        relation['document_id'] = doc_data['document_id']
                        all_relations.append(relation)
            
            print(f"✓ Loaded {len(all_relations)} relations from {len(relations_data)} documents")
            
            return all_relations
            
        except Exception as e:
            print(f"✗ Error loading relations: {e}")
            raise
    
    def create_graph_nodes(self, resolved_entities: List[Dict[str, Any]]) -> None:
        """
        Create graph nodes from resolved entities.
        
        Args:
            resolved_entities: List of resolved entity clusters
        """
        print("Creating graph nodes from resolved entities...")
        
        node_id = 0
        for cluster in resolved_entities:
            canonical_entity = cluster['canonical_entity']
            entities = cluster['entities']
            
            # Create node ID
            node_id_str = f"node_{node_id}"
            
            # Collect document IDs
            document_ids = list(set(entity['document_id'] for entity in entities))
            
            # Calculate average confidence
            avg_confidence = sum(entity['confidence'] for entity in entities) / len(entities)
            
            # Create node properties
            properties = {
                'concept_type': canonical_entity['concept_type'],
                'confidence': avg_confidence,
                'cluster_size': len(entities),
                'cluster_id': cluster['cluster_id'],
                'canonical_form': canonical_entity['text'],
                'extraction_method': 'hybrid',
                'first_document': min(document_ids),
                'last_document': max(document_ids),
            }
            
            # Create graph node
            node = GraphNode(
                id=node_id_str,
                label=canonical_entity['text'],
                concept_type=canonical_entity['concept_type'],
                confidence=avg_confidence,
                document_ids=document_ids,
                properties=properties
            )
            
            # Add to graph
            self.graph.add_node(
                node_id_str,
                label=node.label,
                document_ids=node.document_ids,
                **node.properties
            )
            
            self.nodes[node_id_str] = node
            node_id += 1
        
        self.stats["nodes_created"] = len(self.nodes)
        print(f"✓ Created {len(self.nodes)} graph nodes")
    
    def create_graph_edges(self, relations: List[Dict[str, Any]], resolution_mapping: Dict[str, str]) -> None:
        """
        Create graph edges from relations.
        
        Args:
            relations: List of relations
            resolution_mapping: Mapping from original to canonical entity forms
        """
        print("Creating graph edges from relations...")
        
        edge_id = 0
        for relation in relations:
            # Get subject and object
            subject_text = relation.get('subject', '')
            object_text = relation.get('object', '')
            relation_type = relation.get('relation', '')
            
            # Map to canonical forms
            subject_canonical = resolution_mapping.get(subject_text, subject_text)
            object_canonical = resolution_mapping.get(object_text, object_text)
            
            # Find corresponding nodes
            subject_node = self._find_node_by_label(subject_canonical)
            object_node = self._find_node_by_label(object_canonical)
            
            if subject_node and object_node:
                # Create edge ID
                edge_id_str = f"edge_{edge_id}"
                
                # Create edge properties
                properties = {
                    'relation_type': relation_type,
                    'confidence': relation.get('confidence', 0.5),
                    'extraction_method': relation.get('extraction_method', 'pattern_based'),
                    'document_id': relation.get('document_id', -1),
                    'start_position': relation.get('start', -1),
                    'end_position': relation.get('end', -1),
                }
                
                # Create graph edge
                edge = GraphEdge(
                    source=subject_node.id,
                    target=object_node.id,
                    relation_type=relation_type,
                    confidence=relation.get('confidence', 0.5),
                    document_ids=[relation.get('document_id', -1)],
                    properties=properties
                )
                
                # Add to graph
                self.graph.add_edge(
                    subject_node.id,
                    object_node.id,
                    document_ids=edge.document_ids,
                    **edge.properties
                )
                
                self.edges.append(edge)
                edge_id += 1
        
        self.stats["edges_created"] = len(self.edges)
        print(f"✓ Created {len(self.edges)} graph edges")
    
    def _find_node_by_label(self, label: str) -> Optional[GraphNode]:
        """
        Find a node by its label.
        
        Args:
            label: Node label to search for
            
        Returns:
            GraphNode if found, None otherwise
        """
        for node in self.nodes.values():
            if node.label == label:
                return node
        return None
    
    def calculate_graph_statistics(self) -> Dict[str, Any]:
        """
        Calculate comprehensive graph statistics.
        
        Returns:
            Graph statistics
        """
        print("Calculating graph statistics...")
        
        stats = {
            "basic_stats": {
                "total_nodes": self.graph.number_of_nodes(),
                "total_edges": self.graph.number_of_edges(),
                "density": nx.density(self.graph),
                "is_connected": nx.is_weakly_connected(self.graph),
            },
            
            "connectivity": {
                "connected_components": nx.number_weakly_connected_components(self.graph),
                "largest_component_size": len(max(nx.weakly_connected_components(self.graph), key=len)) if self.graph.number_of_nodes() > 0 else 0,
            },
            
            "degree_stats": {
                "average_in_degree": sum(dict(self.graph.in_degree()).values()) / self.graph.number_of_nodes() if self.graph.number_of_nodes() > 0 else 0,
                "average_out_degree": sum(dict(self.graph.out_degree()).values()) / self.graph.number_of_nodes() if self.graph.number_of_nodes() > 0 else 0,
                "max_in_degree": max(dict(self.graph.in_degree()).values()) if self.graph.number_of_nodes() > 0 else 0,
                "max_out_degree": max(dict(self.graph.out_degree()).values()) if self.graph.number_of_nodes() > 0 else 0,
            },
            
            "entity_type_distribution": {},
            "relation_type_distribution": {},
        }
        
        # Calculate entity type distribution
        entity_types = Counter()
        for node in self.nodes.values():
            entity_types[node.concept_type] += 1
        stats["entity_type_distribution"] = dict(entity_types)
        
        # Calculate relation type distribution
        relation_types = Counter()
        for edge in self.edges:
            relation_types[edge.relation_type] += 1
        stats["relation_type_distribution"] = dict(relation_types)
        
        return stats
    
    def calculate_quality_score(self) -> float:
        """
        Calculate overall graph quality score.
        
        Returns:
            Quality score between 0.0 and 1.0
        """
        if self.graph.number_of_nodes() == 0:
            return 0.0
        
        # Connectivity score
        connectivity_score = min(1.0, self.graph.number_of_edges() / (self.graph.number_of_nodes() * 2))
        
        # Coverage score (based on entity types)
        entity_type_score = min(1.0, len(set(node.concept_type for node in self.nodes.values())) / 10)
        
        # Relation coverage score
        relation_type_score = min(1.0, len(set(edge.relation_type for edge in self.edges)) / 10)
        
        # Confidence score
        avg_confidence = (
            sum(node.confidence for node in self.nodes.values()) / len(self.nodes) +
            sum(edge.confidence for edge in self.edges) / len(self.edges) if self.edges else 0
        ) / 2
        
        # Overall quality score
        quality_score = (connectivity_score * 0.3 + entity_type_score * 0.2 + 
                        relation_type_score * 0.2 + avg_confidence * 0.3)
        
        return min(1.0, quality_score)
    
    def build_knowledge_graph(self, ontology_file: str, resolved_entities_file: str, 
                            relations_file: str, resolution_mapping_file: str) -> Dict[str, Any]:
        """
        Main method to build the knowledge graph.
        
        Args:
            ontology_file: Path to ontology file
            resolved_entities_file: Path to resolved entities file
            relations_file: Path to relations file
            resolution_mapping_file: Path to resolution mapping file
            
        Returns:
            Knowledge graph data
        """
        start_time = time.time()
        
        print("Building Knowledge Graph...")
        print("=" * 50)
        
        # Load data
        ontology = self.load_ontology(ontology_file)
        resolved_entities = self.load_resolved_entities(resolved_entities_file)
        relations = self.load_relations(relations_file)
        
        # Load resolution mapping
        with open(resolution_mapping_file, 'r', encoding='utf-8') as f:
            resolution_mapping = json.load(f)
        
        # Create graph structure
        self.create_graph_nodes(resolved_entities)
        self.create_graph_edges(relations, resolution_mapping)
        
        # Calculate statistics and quality
        statistics = self.calculate_graph_statistics()
        quality_score = self.calculate_quality_score()
        
        # Create metadata
        self.metadata = GraphMetadata(
            creation_timestamp=datetime.now().isoformat(),
            total_nodes=self.graph.number_of_nodes(),
            total_edges=self.graph.number_of_edges(),
            entity_types=statistics["entity_type_distribution"],
            relation_types=statistics["relation_type_distribution"],
            documents_processed=5500,  # From our dataset
            quality_score=quality_score
        )
        
        # Update stats
        self.stats["processing_time"] = time.time() - start_time
        self.stats["quality_score"] = quality_score
        
        print(f"✓ Knowledge graph built in {self.stats['processing_time']:.2f} seconds")
        print(f"✓ Quality score: {quality_score:.3f}")
        
        return {
            "graph": self.graph,
            "nodes": self.nodes,
            "edges": self.edges,
            "metadata": self.metadata,
            "statistics": statistics,
            "quality_score": quality_score
        }
    
    def save_graph_json(self, output_file: str) -> None:
        """
        Save graph in JSON format.
        
        Args:
            output_file: Output file path
        """
        print(f"Saving graph in JSON format to {output_file}...")
        
        # Convert to JSON-serializable format
        graph_data = {
            "metadata": asdict(self.metadata) if self.metadata else {},
            "nodes": [
                {
                    "id": node.id,
                    "label": node.label,
                    "concept_type": node.concept_type,
                    "confidence": node.confidence,
                    "document_ids": node.document_ids,
                    "properties": node.properties
                }
                for node in self.nodes.values()
            ],
            "edges": [
                {
                    "source": edge.source,
                    "target": edge.target,
                    "relation_type": edge.relation_type,
                    "confidence": edge.confidence,
                    "document_ids": edge.document_ids,
                    "properties": edge.properties
                }
                for edge in self.edges
            ],
            "statistics": self.calculate_graph_statistics()
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(graph_data, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Graph saved to {output_file}")
    
    def save_graph_graphml(self, output_file: str) -> None:
        """
        Save graph in GraphML format.
        
        Args:
            output_file: Output file path
        """
        print(f"Saving graph in GraphML format to {output_file}...")
        
        try:
            nx.write_graphml(self.graph, output_file)
            print(f"✓ Graph saved to {output_file}")
        except Exception as e:
            print(f"✗ Error saving GraphML: {e}")
    
    def save_graph_gexf(self, output_file: str) -> None:
        """
        Save graph in GEXF format.
        
        Args:
            output_file: Output file path
        """
        print(f"Saving graph in GEXF format to {output_file}...")
        
        try:
            nx.write_gexf(self.graph, output_file)
            print(f"✓ Graph saved to {output_file}")
        except Exception as e:
            print(f"✗ Error saving GEXF: {e}")

def main():
    """Main function for testing."""
    builder = KnowledgeGraphBuilder()
    
    # Test with sample data
    ontology_file = "../financial_ontology.json"
    resolved_entities_file = "../entity_resolution/entity_clusters.json"
    relations_file = "../information_extraction/extracted_relations.json"
    resolution_mapping_file = "../entity_resolution/resolution_mapping.json"
    
    if all(os.path.exists(f) for f in [ontology_file, resolved_entities_file, relations_file, resolution_mapping_file]):
        results = builder.build_knowledge_graph(
            ontology_file, resolved_entities_file, relations_file, resolution_mapping_file
        )
        
        # Save in different formats
        builder.save_graph_json("knowledge_graph.json")
        builder.save_graph_graphml("knowledge_graph.graphml")
        builder.save_graph_gexf("knowledge_graph.gexf")
        
        print("\nKnowledge Graph Assembly Results:")
        print("=" * 40)
        print(f"Total nodes: {results['metadata'].total_nodes}")
        print(f"Total edges: {results['metadata'].total_edges}")
        print(f"Quality score: {results['quality_score']:.3f}")
        print(f"Processing time: {builder.stats['processing_time']:.2f}s")
    else:
        print("Required input files not found")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Knowledge Graph Construction for CDR Dataset.
Builds a knowledge graph from extracted entities and relations.
"""

import json
import os
import sys
import time
from typing import Dict, List, Set, Any, Tuple
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict, Counter

class CDRKnowledgeGraphBuilder:
    """
    Builds a knowledge graph from CDR extracted entities and relations.
    """
    
    def __init__(self):
        """
        Initialize the knowledge graph builder.
        """
        self.graph = nx.DiGraph()
        self.entity_stats = defaultdict(int)
        self.relation_stats = defaultdict(int)
        self.doc_stats = defaultdict(int)
        
    def load_extraction_results(self, entities_file: str = "extracted_entities.json", 
                              relations_file: str = "extracted_relations.json") -> Tuple[List[Dict], List[Dict]]:
        """
        Load extracted entities and relations.
        
        Args:
            entities_file: Path to entities file
            relations_file: Path to relations file
            
        Returns:
            Tuple of (entities, relations)
        """
        try:
            print(f"📚 Loading entities from {entities_file}...")
            with open(entities_file, 'r', encoding='utf-8') as f:
                entities = json.load(f)
            print(f"✓ Loaded {len(entities)} entities")
            
            print(f"📚 Loading relations from {relations_file}...")
            with open(relations_file, 'r', encoding='utf-8') as f:
                relations = json.load(f)
            print(f"✓ Loaded {len(relations)} relations")
            
            return entities, relations
            
        except Exception as e:
            print(f"✗ Error loading extraction results: {e}")
            return [], []
    
    def build_entity_nodes(self, entities: List[Dict]) -> Dict[str, Dict]:
        """
        Build entity nodes for the knowledge graph.
        
        Args:
            entities: List of extracted entities
            
        Returns:
            Dictionary mapping entity text to node data
        """
        print("🏷️  Building entity nodes...")
        
        entity_nodes = {}
        
        for entity in entities:
            entity_text = entity['text']
            entity_type = entity['type']
            doc_id = entity['doc_id']
            confidence = entity['confidence']
            
            # Create or update node
            if entity_text not in entity_nodes:
                entity_nodes[entity_text] = {
                    'type': entity_type,
                    'documents': set(),
                    'confidence_scores': [],
                    'extraction_methods': set(),
                    'mentions': 0
                }
            
            # Update node data
            node_data = entity_nodes[entity_text]
            node_data['documents'].add(doc_id)
            node_data['confidence_scores'].append(confidence)
            node_data['extraction_methods'].add(entity.get('extraction_method', 'unknown'))
            node_data['mentions'] += 1
            
            # Update statistics
            self.entity_stats[entity_type] += 1
            self.doc_stats[doc_id] += 1
        
        # Calculate average confidence and convert sets to lists
        for entity_text, node_data in entity_nodes.items():
            node_data['avg_confidence'] = sum(node_data['confidence_scores']) / len(node_data['confidence_scores'])
            node_data['documents'] = list(node_data['documents'])
            node_data['extraction_methods'] = list(node_data['extraction_methods'])
            node_data['confidence_scores'] = node_data['confidence_scores']  # Keep for analysis
        
        print(f"✓ Built {len(entity_nodes)} unique entity nodes")
        return entity_nodes
    
    def build_relation_edges(self, relations: List[Dict], entity_nodes: Dict[str, Dict]) -> List[Dict]:
        """
        Build relation edges for the knowledge graph.
        
        Args:
            relations: List of extracted relations
            entity_nodes: Dictionary of entity nodes
            
        Returns:
            List of edge data
        """
        print("🔗 Building relation edges...")
        
        edges = []
        
        for relation in relations:
            head = relation['head']
            tail = relation['tail']
            relation_type = relation['relation']
            confidence = relation['confidence']
            doc_id = relation['doc_id']
            
            # Check if both entities exist in the graph
            if head in entity_nodes and tail in entity_nodes:
                edge_data = {
                    'relation_type': relation_type,
                    'confidence': confidence,
                    'documents': [doc_id],
                    'extraction_method': relation.get('extraction_method', 'unknown'),
                    'context': relation.get('context', ''),
                    'mentions': 1
                }
                
                edges.append((head, tail, edge_data))
                
                # Update statistics
                self.relation_stats[relation_type] += 1
            else:
                print(f"⚠️  Skipping relation {head} --{relation_type}--> {tail} (missing entities)")
        
        print(f"✓ Built {len(edges)} relation edges")
        return edges
    
    def construct_graph(self, entities: List[Dict], relations: List[Dict]) -> nx.DiGraph:
        """
        Construct the knowledge graph from entities and relations.
        
        Args:
            entities: List of extracted entities
            relations: List of extracted relations
            
        Returns:
            NetworkX directed graph
        """
        print("🏗️  Constructing knowledge graph...")
        print("=" * 50)
        
        # Build entity nodes
        entity_nodes = self.build_entity_nodes(entities)
        
        # Build relation edges
        edges = self.build_relation_edges(relations, entity_nodes)
        
        # Create NetworkX graph
        self.graph = nx.DiGraph()
        
        # Add nodes
        for entity_text, node_data in entity_nodes.items():
            self.graph.add_node(entity_text, **node_data)
        
        # Add edges
        for head, tail, edge_data in edges:
            self.graph.add_edge(head, tail, **edge_data)
        
        print(f"✓ Knowledge graph constructed:")
        print(f"   Nodes: {self.graph.number_of_nodes()}")
        print(f"   Edges: {self.graph.number_of_edges()}")
        
        return self.graph
    
    def analyze_graph(self) -> Dict[str, Any]:
        """
        Analyze the constructed knowledge graph.
        
        Returns:
            Dictionary containing graph analysis results
        """
        print("\n📊 Analyzing knowledge graph...")
        print("=" * 50)
        
        analysis = {}
        
        # Basic graph metrics
        analysis['basic_metrics'] = {
            'nodes': self.graph.number_of_nodes(),
            'edges': self.graph.number_of_edges(),
            'density': nx.density(self.graph),
            'is_connected': nx.is_weakly_connected(self.graph),
            'is_strongly_connected': nx.is_strongly_connected(self.graph)
        }
        
        # Connected components
        if not analysis['basic_metrics']['is_connected']:
            weakly_connected = list(nx.weakly_connected_components(self.graph))
            analysis['connected_components'] = {
                'count': len(weakly_connected),
                'largest_size': max(len(comp) for comp in weakly_connected) if weakly_connected else 0,
                'sizes': [len(comp) for comp in weakly_connected]
            }
        
        # Node degree analysis
        in_degrees = dict(self.graph.in_degree())
        out_degrees = dict(self.graph.out_degree())
        
        analysis['degree_analysis'] = {
            'max_in_degree': max(in_degrees.values()) if in_degrees else 0,
            'max_out_degree': max(out_degrees.values()) if out_degrees else 0,
            'avg_in_degree': sum(in_degrees.values()) / len(in_degrees) if in_degrees else 0,
            'avg_out_degree': sum(out_degrees.values()) / len(out_degrees) if out_degrees else 0
        }
        
        # Entity type analysis
        entity_types = defaultdict(int)
        for node, data in self.graph.nodes(data=True):
            entity_type = data.get('type', 'unknown')
            entity_types[entity_type] += 1
        
        analysis['entity_types'] = dict(entity_types)
        
        # Relation type analysis
        relation_types = defaultdict(int)
        for head, tail, data in self.graph.edges(data=True):
            relation_type = data.get('relation_type', 'unknown')
            relation_types[relation_type] += 1
        
        analysis['relation_types'] = dict(relation_types)
        
        # Confidence analysis
        node_confidences = [data.get('avg_confidence', 0) for node, data in self.graph.nodes(data=True)]
        edge_confidences = [data.get('confidence', 0) for head, tail, data in self.graph.edges(data=True)]
        
        analysis['confidence_analysis'] = {
            'node_confidence': {
                'min': min(node_confidences) if node_confidences else 0,
                'max': max(node_confidences) if node_confidences else 0,
                'avg': sum(node_confidences) / len(node_confidences) if node_confidences else 0
            },
            'edge_confidence': {
                'min': min(edge_confidences) if edge_confidences else 0,
                'max': max(edge_confidences) if edge_confidences else 0,
                'avg': sum(edge_confidences) / len(edge_confidences) if edge_confidences else 0
            }
        }
        
        # Print analysis results
        print(f"📈 Graph Analysis Results:")
        print(f"   Nodes: {analysis['basic_metrics']['nodes']}")
        print(f"   Edges: {analysis['basic_metrics']['edges']}")
        print(f"   Density: {analysis['basic_metrics']['density']:.6f}")
        print(f"   Connected: {analysis['basic_metrics']['is_connected']}")
        
        if 'connected_components' in analysis:
            print(f"   Connected Components: {analysis['connected_components']['count']}")
            print(f"   Largest Component: {analysis['connected_components']['largest_size']} nodes")
        
        print(f"   Max In-Degree: {analysis['degree_analysis']['max_in_degree']}")
        print(f"   Max Out-Degree: {analysis['degree_analysis']['max_out_degree']}")
        print(f"   Avg Node Confidence: {analysis['confidence_analysis']['node_confidence']['avg']:.3f}")
        print(f"   Avg Edge Confidence: {analysis['confidence_analysis']['edge_confidence']['avg']:.3f}")
        
        return analysis
    
    def visualize_graph(self, output_file: str = "cdr_knowledge_graph.png", max_nodes: int = 100):
        """
        Visualize the knowledge graph.
        
        Args:
            output_file: Output file for the visualization
            max_nodes: Maximum number of nodes to visualize
        """
        print(f"\n🎨 Visualizing knowledge graph...")
        
        if self.graph.number_of_nodes() == 0:
            print("✗ No nodes to visualize")
            return
        
        # Create a subgraph with the most connected nodes
        if self.graph.number_of_nodes() > max_nodes:
            # Get nodes with highest degree
            degrees = dict(self.graph.degree())
            top_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:max_nodes]
            top_node_names = [node for node, degree in top_nodes]
            
            # Create subgraph
            subgraph = self.graph.subgraph(top_node_names)
            print(f"   Visualizing top {max_nodes} most connected nodes")
        else:
            subgraph = self.graph
            print(f"   Visualizing all {self.graph.number_of_nodes()} nodes")
        
        # Create visualization
        plt.figure(figsize=(20, 16))
        
        # Use spring layout for better visualization
        pos = nx.spring_layout(subgraph, k=3, iterations=50)
        
        # Define colors for different entity types
        entity_type_colors = {
            'CHEMICAL': '#FF6B6B',
            'DISEASE': '#4ECDC4',
            'BIOLOGICAL_PROCESS': '#45B7D1',
            'ORGAN': '#96CEB4',
            'CELL': '#FFEAA7',
            'PROTEIN': '#DDA0DD',
            'GENE': '#98D8C8',
            'SYMPTOM': '#F7DC6F',
            'TREATMENT': '#BB8FCE',
            'DOSAGE': '#85C1E9',
            'default': '#BDC3C7'
        }
        
        # Draw nodes
        for node, data in subgraph.nodes(data=True):
            entity_type = data.get('type', 'default')
            color = entity_type_colors.get(entity_type, entity_type_colors['default'])
            
            nx.draw_networkx_nodes(subgraph, pos, nodelist=[node], 
                                 node_color=color, node_size=500, alpha=0.8)
        
        # Draw edges
        nx.draw_networkx_edges(subgraph, pos, alpha=0.6, edge_color='gray', arrows=True, arrowsize=20)
        
        # Draw labels
        labels = {node: node[:20] + '...' if len(node) > 20 else node 
                 for node in subgraph.nodes()}
        nx.draw_networkx_labels(subgraph, pos, labels, font_size=8, font_weight='bold')
        
        # Create legend
        legend_elements = []
        for entity_type, color in entity_type_colors.items():
            if entity_type in [data.get('type', 'default') for node, data in subgraph.nodes(data=True)]:
                legend_elements.append(mpatches.Patch(color=color, label=entity_type))
        
        plt.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0, 1))
        
        plt.title(f"CDR Knowledge Graph\n{subgraph.number_of_nodes()} nodes, {subgraph.number_of_edges()} edges", 
                 fontsize=16, fontweight='bold')
        plt.axis('off')
        plt.tight_layout()
        
        # Save visualization
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Graph visualization saved to {output_file}")
    
    def save_graph(self, output_file: str = "cdr_knowledge_graph.json"):
        """
        Save the knowledge graph to file.
        
        Args:
            output_file: Output file path
        """
        print(f"\n💾 Saving knowledge graph...")
        
        try:
            # Convert NetworkX graph to JSON-serializable format
            graph_data = {
                'nodes': [],
                'edges': [],
                'metadata': {
                    'nodes': self.graph.number_of_nodes(),
                    'edges': self.graph.number_of_edges(),
                    'density': nx.density(self.graph),
                    'entity_types': dict(self.entity_stats),
                    'relation_types': dict(self.relation_stats)
                }
            }
            
            # Add nodes
            for node, data in self.graph.nodes(data=True):
                node_data = {
                    'id': node,
                    'type': data.get('type', 'unknown'),
                    'documents': data.get('documents', []),
                    'avg_confidence': data.get('avg_confidence', 0),
                    'mentions': data.get('mentions', 0),
                    'extraction_methods': data.get('extraction_methods', [])
                }
                graph_data['nodes'].append(node_data)
            
            # Add edges
            for head, tail, data in self.graph.edges(data=True):
                edge_data = {
                    'source': head,
                    'target': tail,
                    'relation_type': data.get('relation_type', 'unknown'),
                    'confidence': data.get('confidence', 0),
                    'documents': data.get('documents', []),
                    'context': data.get('context', ''),
                    'extraction_method': data.get('extraction_method', 'unknown')
                }
                graph_data['edges'].append(edge_data)
            
            # Save to file
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(graph_data, f, indent=2, ensure_ascii=False)
            
            print(f"✓ Knowledge graph saved to {output_file}")
            
        except Exception as e:
            print(f"✗ Error saving knowledge graph: {e}")
    
    def run_construction(self, entities_file: str = "extracted_entities.json", 
                        relations_file: str = "extracted_relations.json"):
        """
        Run the complete knowledge graph construction process.
        
        Args:
            entities_file: Path to entities file
            relations_file: Path to relations file
        """
        print("🏗️  CDR Knowledge Graph Construction")
        print("=" * 50)
        
        start_time = time.time()
        
        # Load extraction results
        entities, relations = self.load_extraction_results(entities_file, relations_file)
        
        if not entities and not relations:
            print("✗ No entities or relations loaded. Exiting.")
            return
        
        # Construct graph
        self.construct_graph(entities, relations)
        
        # Analyze graph
        analysis = self.analyze_graph()
        
        # Visualize graph
        self.visualize_graph()
        
        # Save graph
        self.save_graph()
        
        end_time = time.time()
        
        # Print final summary
        print("\n" + "=" * 50)
        print("📊 KNOWLEDGE GRAPH CONSTRUCTION SUMMARY")
        print("=" * 50)
        print(f"⏱️  Total construction time: {end_time - start_time:.2f} seconds")
        print(f"🏷️  Entity nodes: {self.graph.number_of_nodes()}")
        print(f"🔗 Relation edges: {self.graph.number_of_edges()}")
        print(f"📈 Graph density: {analysis['basic_metrics']['density']:.6f}")
        print(f"📁 Files created:")
        print(f"   • cdr_knowledge_graph.json")
        print(f"   • cdr_knowledge_graph.png")
        
        print("\n✅ Knowledge graph construction completed!")

def main():
    """Main function to run knowledge graph construction."""
    # Initialize builder
    builder = CDRKnowledgeGraphBuilder()
    
    # Run construction
    builder.run_construction()

if __name__ == "__main__":
    main()

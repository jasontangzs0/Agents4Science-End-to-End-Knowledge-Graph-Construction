#!/usr/bin/env python3
"""
Knowledge Graph Visualization for DocRED Information Extraction Results.
Creates a visual representation of the extracted entities and relations.
"""

import json
import networkx as nx
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
import random

def load_extraction_results(file_path="ie_results.json"):
    """Load the IE results from JSON file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def create_knowledge_graph(entities, relations, max_nodes=50):
    """
    Create a NetworkX knowledge graph from entities and relations.
    
    Args:
        entities: List of extracted entities
        relations: List of extracted relations
        max_nodes: Maximum number of nodes to include in visualization
    """
    G = nx.DiGraph()
    
    # Add entities as nodes
    entity_counter = Counter()
    for entity in entities:
        entity_text = entity['text']
        entity_type = entity['type']
        
        # Count occurrences to prioritize important entities
        entity_counter[entity_text] += 1
    
    # Add top entities as nodes
    top_entities = dict(entity_counter.most_common(max_nodes))
    
    for entity_text, count in top_entities.items():
        # Find entity type for this text
        entity_type = next((e['type'] for e in entities if e['text'] == entity_text), 'UNKNOWN')
        
        G.add_node(entity_text, 
                  entity_type=entity_type, 
                  count=count,
                  size=min(20, max(5, count * 2)))
    
    # Add relations as edges
    for relation in relations:
        head = relation['head']
        tail = relation['tail']
        rel_type = relation['relation']
        confidence = relation['confidence']
        
        # Only add edges if both nodes exist in the graph
        if head in G.nodes and tail in G.nodes:
            G.add_edge(head, tail, 
                      relation=rel_type, 
                      confidence=confidence)
    
    return G

def visualize_knowledge_graph(G, title="DocRED Knowledge Graph"):
    """
    Visualize the knowledge graph using matplotlib.
    
    Args:
        G: NetworkX graph
        title: Title for the plot
    """
    plt.figure(figsize=(20, 16))
    
    # Define colors for different entity types
    entity_colors = {
        'PERSON': '#FF6B6B',
        'ORGANIZATION': '#4ECDC4', 
        'LOCATION': '#45B7D1',
        'EVENT': '#96CEB4',
        'CONCEPT': '#FFEAA7',
        'TIME': '#DDA0DD',
        'MISC': '#98D8C8',
        'NUM': '#F7DC6F',
        'UNKNOWN': '#BDC3C7'
    }
    
    # Get node colors based on entity types
    node_colors = []
    for node in G.nodes():
        entity_type = G.nodes[node].get('entity_type', 'UNKNOWN')
        node_colors.append(entity_colors.get(entity_type, '#BDC3C7'))
    
    # Get node sizes based on entity counts
    node_sizes = [G.nodes[node].get('size', 10) for node in G.nodes()]
    
    # Create layout
    pos = nx.spring_layout(G, k=3, iterations=50)
    
    # Draw nodes
    nx.draw_networkx_nodes(G, pos, 
                          node_color=node_colors,
                          node_size=node_sizes,
                          alpha=0.8)
    
    # Draw edges
    nx.draw_networkx_edges(G, pos, 
                          edge_color='gray',
                          alpha=0.6,
                          arrows=True,
                          arrowsize=20,
                          arrowstyle='->')
    
    # Draw labels (only for important nodes)
    important_nodes = [node for node in G.nodes() if G.nodes[node].get('count', 0) > 2]
    labels = {node: node for node in important_nodes}
    nx.draw_networkx_labels(G, pos, labels, font_size=8, font_weight='bold')
    
    # Create legend
    legend_elements = [plt.Line2D([0], [0], marker='o', color='w', 
                                 markerfacecolor=color, markersize=10, label=entity_type)
                      for entity_type, color in entity_colors.items()]
    plt.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1, 1))
    
    plt.title(title, fontsize=16, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('docred_knowledge_graph.png', dpi=300, bbox_inches='tight')
    print("✓ Knowledge graph saved as 'docred_knowledge_graph.png'")
    
    return plt

def analyze_knowledge_graph(G):
    """Analyze the knowledge graph structure."""
    print("\n" + "=" * 60)
    print("📊 KNOWLEDGE GRAPH ANALYSIS")
    print("=" * 60)
    
    # Basic statistics
    print(f"\n🔢 Basic Statistics:")
    print(f"   • Total Nodes (Entities): {G.number_of_nodes()}")
    print(f"   • Total Edges (Relations): {G.number_of_edges()}")
    print(f"   • Average Degree: {sum(dict(G.degree()).values()) / G.number_of_nodes():.2f}")
    
    # Entity type distribution
    entity_types = defaultdict(int)
    for node in G.nodes():
        entity_type = G.nodes[node].get('entity_type', 'UNKNOWN')
        entity_types[entity_type] += 1
    
    print(f"\n🎯 Entity Type Distribution:")
    for entity_type, count in sorted(entity_types.items(), key=lambda x: x[1], reverse=True):
        print(f"   • {entity_type}: {count}")
    
    # Relation type distribution
    relation_types = defaultdict(int)
    for edge in G.edges(data=True):
        relation_type = edge[2].get('relation', 'UNKNOWN')
        relation_types[relation_type] += 1
    
    print(f"\n🔗 Relation Type Distribution:")
    for relation_type, count in sorted(relation_types.items(), key=lambda x: x[1], reverse=True):
        print(f"   • {relation_type}: {count}")
    
    # Most connected entities
    degree_centrality = nx.degree_centrality(G)
    top_entities = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)[:10]
    
    print(f"\n🌟 Most Connected Entities:")
    for entity, centrality in top_entities:
        entity_type = G.nodes[entity].get('entity_type', 'UNKNOWN')
        count = G.nodes[entity].get('count', 0)
        print(f"   • {entity} ({entity_type}): {centrality:.3f} centrality, {count} occurrences")
    
    # Graph connectivity
    if nx.is_weakly_connected(G):
        print(f"\n🔗 Graph Connectivity: Connected")
    else:
        components = list(nx.weakly_connected_components(G))
        print(f"\n🔗 Graph Connectivity: {len(components)} connected components")
        print(f"   • Largest component: {len(max(components, key=len))} nodes")

def create_knowledge_graph_summary(entities, relations):
    """Create a summary of the knowledge graph structure."""
    print("\n" + "=" * 60)
    print("🧠 DOCRED KNOWLEDGE GRAPH SUMMARY")
    print("=" * 60)
    
    # Entity statistics
    entity_types = Counter(e['type'] for e in entities)
    print(f"\n📊 Entity Statistics:")
    print(f"   • Total Entities: {len(entities)}")
    print(f"   • Unique Entity Types: {len(entity_types)}")
    print(f"   • Entity Type Distribution:")
    for entity_type, count in entity_types.most_common():
        print(f"     - {entity_type}: {count} ({count/len(entities)*100:.1f}%)")
    
    # Relation statistics
    relation_types = Counter(r['relation'] for r in relations)
    print(f"\n🔗 Relation Statistics:")
    print(f"   • Total Relations: {len(relations)}")
    print(f"   • Unique Relation Types: {len(relation_types)}")
    print(f"   • Relation Type Distribution:")
    for relation_type, count in relation_types.most_common():
        print(f"     - {relation_type}: {count} ({count/len(relations)*100:.1f}%)")
    
    # Document coverage
    documents_with_entities = len(set(e['document_id'] for e in entities))
    documents_with_relations = len(set(r['document_id'] for r in relations))
    print(f"\n📄 Document Coverage:")
    print(f"   • Documents with Entities: {documents_with_entities}")
    print(f"   • Documents with Relations: {documents_with_relations}")
    
    # Sample knowledge graph facts
    print(f"\n💡 Sample Knowledge Graph Facts:")
    sample_relations = random.sample(relations, min(10, len(relations)))
    for i, relation in enumerate(sample_relations, 1):
        print(f"   {i}. {relation['head']} --[{relation['relation']}]--> {relation['tail']}")

def main():
    """Main function to create and analyze the knowledge graph."""
    print("🧠 DocRED Knowledge Graph Visualization")
    print("=" * 60)
    
    # Load extraction results
    print("📚 Loading extraction results...")
    results = load_extraction_results()
    entities = results['entities']
    relations = results['relations']
    
    print(f"✓ Loaded {len(entities)} entities and {len(relations)} relations")
    
    # Create knowledge graph summary
    create_knowledge_graph_summary(entities, relations)
    
    # Create NetworkX graph
    print(f"\n🕸️ Creating knowledge graph...")
    G = create_knowledge_graph(entities, relations, max_nodes=100)
    
    # Analyze the graph
    analyze_knowledge_graph(G)
    
    # Visualize the graph
    print(f"\n🎨 Creating visualization...")
    plt = visualize_knowledge_graph(G, "DocRED Knowledge Graph (Top 100 Entities)")
    
    print(f"\n✅ Knowledge graph analysis completed!")
    print(f"📁 Files generated:")
    print(f"   • docred_knowledge_graph.png - Visual representation")
    print(f"   • NetworkX graph object with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")

if __name__ == "__main__":
    main()

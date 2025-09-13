#!/usr/bin/env python3
"""
Test script for Knowledge Graph Assembly system.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from graph_builder import KnowledgeGraphBuilder
import json

def test_knowledge_graph_assembly():
    """Test knowledge graph assembly on sample data."""
    
    print("Testing Knowledge Graph Assembly System...")
    print("=" * 50)
    
    # Initialize builder
    builder = KnowledgeGraphBuilder()
    
    # Test data loading
    print("Testing data loading...")
    
    # Check if input files exist
    required_files = [
        "../financial_ontology.json",
        "../entity_resolution/entity_clusters.json",
        "../information_extraction/extracted_relations.json",
        "../entity_resolution/resolution_mapping.json"
    ]
    
    missing_files = []
    for file_path in required_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)
    
    if missing_files:
        print(f"✗ Missing required files: {missing_files}")
        print("Please run the previous pipeline stages first.")
        return
    
    print("✓ All required input files found")
    
    # Test ontology loading
    print("\nTesting ontology loading...")
    try:
        ontology = builder.load_ontology("../financial_ontology.json")
        print(f"✓ Ontology loaded: {len(ontology.get('concepts', {}))} concepts, {len(ontology.get('relations', []))} relations")
    except Exception as e:
        print(f"✗ Error loading ontology: {e}")
        return
    
    # Test resolved entities loading
    print("\nTesting resolved entities loading...")
    try:
        resolved_entities = builder.load_resolved_entities("../entity_resolution/entity_clusters.json")
        print(f"✓ Resolved entities loaded: {len(resolved_entities)} clusters")
    except Exception as e:
        print(f"✗ Error loading resolved entities: {e}")
        return
    
    # Test relations loading
    print("\nTesting relations loading...")
    try:
        relations = builder.load_relations("../information_extraction/extracted_relations.json")
        print(f"✓ Relations loaded: {len(relations)} relations")
    except Exception as e:
        print(f"✗ Error loading relations: {e}")
        return
    
    # Test resolution mapping loading
    print("\nTesting resolution mapping loading...")
    try:
        with open("../entity_resolution/resolution_mapping.json", 'r', encoding='utf-8') as f:
            resolution_mapping = json.load(f)
        print(f"✓ Resolution mapping loaded: {len(resolution_mapping)} mappings")
    except Exception as e:
        print(f"✗ Error loading resolution mapping: {e}")
        return
    
    # Test graph building
    print("\nTesting knowledge graph building...")
    try:
        results = builder.build_knowledge_graph(
            "../financial_ontology.json",
            "../entity_resolution/entity_clusters.json",
            "../information_extraction/extracted_relations.json",
            "../entity_resolution/resolution_mapping.json"
        )
        
        print(f"✓ Knowledge graph built successfully!")
        print(f"   - Nodes: {results['metadata'].total_nodes}")
        print(f"   - Edges: {results['metadata'].total_edges}")
        print(f"   - Quality Score: {results['quality_score']:.3f}")
        print(f"   - Processing Time: {builder.stats['processing_time']:.2f}s")
        
    except Exception as e:
        print(f"✗ Error building knowledge graph: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Test graph export
    print("\nTesting graph export...")
    try:
        # Test JSON export
        builder.save_graph_json("test_knowledge_graph.json")
        print("✓ JSON export successful")
        
        # Test GraphML export
        builder.save_graph_graphml("test_knowledge_graph.graphml")
        print("✓ GraphML export successful")
        
        # Test GEXF export
        builder.save_graph_gexf("test_knowledge_graph.gexf")
        print("✓ GEXF export successful")
        
    except Exception as e:
        print(f"✗ Error exporting graph: {e}")
        return
    
    # Test statistics calculation
    print("\nTesting statistics calculation...")
    try:
        stats = builder.calculate_graph_statistics()
        print(f"✓ Statistics calculated:")
        print(f"   - Graph density: {stats['basic_stats']['density']:.4f}")
        print(f"   - Connected components: {stats['connectivity']['connected_components']}")
        print(f"   - Average in-degree: {stats['degree_stats']['average_in_degree']:.2f}")
        print(f"   - Average out-degree: {stats['degree_stats']['average_out_degree']:.2f}")
        
    except Exception as e:
        print(f"✗ Error calculating statistics: {e}")
        return
    
    print("\n✓ Knowledge Graph Assembly test completed successfully!")
    print("The system is ready to process the full dataset.")

if __name__ == "__main__":
    test_knowledge_graph_assembly()

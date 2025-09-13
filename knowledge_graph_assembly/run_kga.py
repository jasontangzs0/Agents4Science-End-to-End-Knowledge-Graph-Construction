#!/usr/bin/env python3
"""
Main script to run Knowledge Graph Assembly on the full dataset.
"""

import os
import sys
import json
import time
from typing import Dict, Any

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from graph_builder import KnowledgeGraphBuilder
from kga_config import get_config

def print_banner():
    """Print the banner for Knowledge Graph Assembly."""
    print("=" * 60)
    print("🕸️  KNOWLEDGE GRAPH ASSEMBLY (KGA) - Stage 4")
    print("=" * 60)
    print("Building the final knowledge graph from resolved entities and relations")
    print("=" * 60)

def print_progress(current: int, total: int, message: str = ""):
    """Print progress information."""
    percentage = (current / total) * 100 if total > 0 else 0
    print(f"📊 Progress: {percentage:.1f}% ({current}/{total}) - {message}")

def check_input_files(config: Dict[str, Any]) -> bool:
    """
    Check if all required input files exist.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        True if all files exist, False otherwise
    """
    required_files = [
        config["processing"]["ontology_file"],
        config["processing"]["resolved_entities_file"],
        config["processing"]["relations_file"],
        config["processing"]["resolution_mapping_file"],
    ]
    
    missing_files = []
    for file_path in required_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)
    
    if missing_files:
        print("✗ Missing required input files:")
        for file_path in missing_files:
            print(f"   - {file_path}")
        return False
    
    print("✓ All required input files found")
    return True

def run_knowledge_graph_assembly(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run knowledge graph assembly.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Knowledge graph assembly results
    """
    print("\n🕸️  Starting Knowledge Graph Assembly...")
    print("-" * 40)
    
    # Initialize builder
    builder = KnowledgeGraphBuilder()
    
    # Run assembly
    start_time = time.time()
    results = builder.build_knowledge_graph(
        ontology_file=config["processing"]["ontology_file"],
        resolved_entities_file=config["processing"]["resolved_entities_file"],
        relations_file=config["processing"]["relations_file"],
        resolution_mapping_file=config["processing"]["resolution_mapping_file"]
    )
    end_time = time.time()
    
    print(f"✓ Knowledge graph assembly completed in {end_time - start_time:.2f} seconds")
    
    return results

def analyze_results(results: Dict[str, Any]) -> None:
    """
    Analyze and display knowledge graph assembly results.
    
    Args:
        results: Knowledge graph assembly results
    """
    metadata = results["metadata"]
    statistics = results["statistics"]
    quality_score = results["quality_score"]
    
    print("\n📋 Knowledge Graph Assembly Results")
    print("=" * 50)
    
    print(f"📊 Basic Statistics:")
    print(f"   - Total Nodes: {metadata.total_nodes:,}")
    print(f"   - Total Edges: {metadata.total_edges:,}")
    print(f"   - Graph Density: {statistics['basic_stats']['density']:.4f}")
    print(f"   - Quality Score: {quality_score:.3f}")
    print(f"   - Processing Time: {results.get('processing_time', 0):.2f}s")
    
    print(f"\n🔗 Connectivity:")
    print(f"   - Connected Components: {statistics['connectivity']['connected_components']}")
    print(f"   - Largest Component: {statistics['connectivity']['largest_component_size']} nodes")
    print(f"   - Is Connected: {statistics['basic_stats']['is_connected']}")
    
    print(f"\n📈 Degree Statistics:")
    print(f"   - Average In-Degree: {statistics['degree_stats']['average_in_degree']:.2f}")
    print(f"   - Average Out-Degree: {statistics['degree_stats']['average_out_degree']:.2f}")
    print(f"   - Max In-Degree: {statistics['degree_stats']['max_in_degree']}")
    print(f"   - Max Out-Degree: {statistics['degree_stats']['max_out_degree']}")
    
    print(f"\n🏷️  Entity Type Distribution:")
    for entity_type, count in sorted(statistics['entity_type_distribution'].items(), key=lambda x: x[1], reverse=True):
        print(f"   {entity_type}: {count:,} nodes")
    
    print(f"\n🔗 Relation Type Distribution:")
    for relation_type, count in sorted(statistics['relation_type_distribution'].items(), key=lambda x: x[1], reverse=True):
        print(f"   {relation_type}: {count:,} edges")
    
    # Show sample nodes and edges
    if results["nodes"]:
        print(f"\n📝 Sample Nodes:")
        node_list = list(results["nodes"].values())[:5]
        for i, node in enumerate(node_list):
            print(f"   Node {i+1}: '{node.label}' ({node.concept_type}, conf: {node.confidence:.2f})")
    
    if results["edges"]:
        print(f"\n🔗 Sample Edges:")
        edge_list = results["edges"][:5]
        for i, edge in enumerate(edge_list):
            source_label = results["nodes"][edge.source].label if edge.source in results["nodes"] else edge.source
            target_label = results["nodes"][edge.target].label if edge.target in results["nodes"] else edge.target
            print(f"   Edge {i+1}: '{source_label}' --[{edge.relation_type}]--> '{target_label}' (conf: {edge.confidence:.2f})")

def save_results(results: Dict[str, Any], config: Dict[str, Any]) -> None:
    """
    Save knowledge graph assembly results.
    
    Args:
        results: Knowledge graph assembly results
        config: Configuration dictionary
    """
    print(f"\n💾 Saving results...")
    
    # Create output directory if it doesn't exist
    output_dir = config["output"]["output_directory"]
    os.makedirs(output_dir, exist_ok=True)
    
    # Get file names
    files = config["output"]["files"]
    
    # Save in different formats
    builder = KnowledgeGraphBuilder()
    builder.graph = results["graph"]
    builder.nodes = results["nodes"]
    builder.edges = results["edges"]
    builder.metadata = results["metadata"]
    
    # JSON format
    json_file = os.path.join(output_dir, files["json_graph"])
    builder.save_graph_json(json_file)
    
    # GraphML format
    if "graphml" in config["storage"]["output_formats"]:
        graphml_file = os.path.join(output_dir, files["graphml_file"])
        builder.save_graph_graphml(graphml_file)
    
    # GEXF format
    if "gexf" in config["storage"]["output_formats"]:
        gexf_file = os.path.join(output_dir, files["gexf_file"])
        builder.save_graph_gexf(gexf_file)
    
    # Save statistics
    statistics_file = os.path.join(output_dir, files["statistics_file"])
    with open(statistics_file, 'w', encoding='utf-8') as f:
        json.dump(results["statistics"], f, indent=2, ensure_ascii=False)
    
    # Save metadata
    metadata_file = os.path.join(output_dir, files["metadata_file"])
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(results["metadata"].__dict__, f, indent=2, ensure_ascii=False)
    
    # Save combined results
    combined_results = {
        "metadata": results["metadata"].__dict__,
        "statistics": results["statistics"],
        "quality_score": results["quality_score"],
        "processing_time": results.get("processing_time", 0),
        "creation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    
    analysis_file = os.path.join(output_dir, files["analysis_file"])
    with open(analysis_file, 'w', encoding='utf-8') as f:
        json.dump(combined_results, f, indent=2, ensure_ascii=False)
    
    print("✓ Results saved successfully")
    print(f"   - JSON Graph: {files['json_graph']}")
    if "graphml" in config["storage"]["output_formats"]:
        print(f"   - GraphML: {files['graphml_file']}")
    if "gexf" in config["storage"]["output_formats"]:
        print(f"   - GEXF: {files['gexf_file']}")
    print(f"   - Statistics: {files['statistics_file']}")
    print(f"   - Metadata: {files['metadata_file']}")
    print(f"   - Analysis: {files['analysis_file']}")

def main():
    """Main function to run knowledge graph assembly."""
    print_banner()
    
    # Get configuration
    config = get_config()
    
    # Check input files
    if not check_input_files(config):
        return
    
    try:
        # Run knowledge graph assembly
        results = run_knowledge_graph_assembly(config)
        
        # Analyze results
        analyze_results(results)
        
        # Save results
        save_results(results, config)
        
        print(f"\n🎉 Knowledge Graph Assembly completed successfully!")
        print(f"📋 Ready for Stage 5: Benchmarking Framework")
        
    except Exception as e:
        print(f"✗ Error during knowledge graph assembly: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

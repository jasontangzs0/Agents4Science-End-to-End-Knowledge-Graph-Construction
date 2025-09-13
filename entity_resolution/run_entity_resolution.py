#!/usr/bin/env python3
"""
Main script to run Entity Resolution on the full dataset.
"""

import os
import sys
import json
import time
from typing import Dict, Any

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from entity_resolver import EntityResolver
from er_config import get_config

def print_banner():
    """Print the banner for Entity Resolution."""
    print("=" * 60)
    print("🔗 ENTITY RESOLUTION (ER) - Stage 3")
    print("=" * 60)
    print("Resolving duplicate entity mentions across the corpus")
    print("=" * 60)

def print_progress(current: int, total: int, message: str = ""):
    """Print progress information."""
    percentage = (current / total) * 100 if total > 0 else 0
    print(f"📊 Progress: {percentage:.1f}% ({current}/{total}) - {message}")

def load_ie_results(entities_file: str, relations_file: str) -> Dict[str, Any]:
    """
    Load Information Extraction results.
    
    Args:
        entities_file: Path to extracted entities file
        relations_file: Path to extracted relations file
        
    Returns:
        Dictionary containing IE results
    """
    print("Loading Information Extraction results...")
    
    # Load entities
    with open(entities_file, 'r', encoding='utf-8') as f:
        entities_data = json.load(f)
    
    # Load relations
    with open(relations_file, 'r', encoding='utf-8') as f:
        relations_data = json.load(f)
    
    print(f"✓ Loaded {len(entities_data)} documents with entities")
    print(f"✓ Loaded {len(relations_data)} documents with relations")
    
    return {
        "entities": entities_data,
        "relations": relations_data
    }

def run_entity_resolution(entities_file: str) -> Dict[str, Any]:
    """
    Run entity resolution on the extracted entities.
    
    Args:
        entities_file: Path to entities file
        
    Returns:
        Entity resolution results
    """
    print("\n🔗 Starting Entity Resolution...")
    print("-" * 40)
    
    # Initialize resolver
    resolver = EntityResolver()
    
    # Run resolution
    start_time = time.time()
    results = resolver.resolve_entities(entities_file)
    end_time = time.time()
    
    print(f"✓ Entity resolution completed in {end_time - start_time:.2f} seconds")
    
    return results

def analyze_results(results: Dict[str, Any]) -> None:
    """
    Analyze and display entity resolution results.
    
    Args:
        results: Entity resolution results
    """
    stats = results["statistics"]
    
    print("\n📋 Entity Resolution Results")
    print("=" * 50)
    
    print(f"📊 Statistics:")
    print(f"   - Total Entities: {stats['total_entities']:,}")
    print(f"   - Total Clusters: {stats['total_clusters']:,}")
    print(f"   - Entities Resolved: {stats['entities_resolved']:,}")
    print(f"   - Processing Time: {stats['processing_time']:.2f}s")
    
    # Calculate resolution rate
    resolution_rate = (stats['entities_resolved'] / stats['total_entities']) * 100 if stats['total_entities'] > 0 else 0
    print(f"   - Resolution Rate: {resolution_rate:.1f}%")
    
    print(f"\n🏷️  Entity Type Distribution:")
    for entity_type, count in sorted(stats['entity_type_stats'].items(), key=lambda x: x[1], reverse=True):
        print(f"   {entity_type}: {count:,} entities")
    
    print(f"\n🔗 Cluster Size Distribution:")
    for size, count in sorted(stats['cluster_size_distribution'].items()):
        print(f"   Size {size}: {count:,} clusters")
    
    # Show sample clusters
    clusters = results["clusters"]
    if clusters:
        print(f"\n📝 Sample Clusters:")
        for i, cluster in enumerate(clusters[:5]):  # Show first 5 clusters
            print(f"   Cluster {i+1}: '{cluster.canonical_entity.text}' ({len(cluster.entities)} entities)")
            for entity in cluster.entities[:3]:  # Show first 3 entities in cluster
                print(f"     - {entity.text} (doc: {entity.document_id})")
            if len(cluster.entities) > 3:
                print(f"     ... and {len(cluster.entities) - 3} more")

def save_results(results: Dict[str, Any], output_dir: str = ".") -> None:
    """
    Save entity resolution results.
    
    Args:
        results: Entity resolution results
        output_dir: Output directory
    """
    print(f"\n💾 Saving results to {output_dir}...")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Save clusters
    clusters_data = []
    for cluster in results["clusters"]:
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
        json.dump(results["mapping"], f, indent=2, ensure_ascii=False)
    
    # Save statistics
    with open(os.path.join(output_dir, "er_statistics.json"), 'w', encoding='utf-8') as f:
        json.dump(results["statistics"], f, indent=2, ensure_ascii=False)
    
    # Save combined results
    combined_results = {
        "metadata": {
            "processing_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_entities": results["statistics"]["total_entities"],
            "total_clusters": results["statistics"]["total_clusters"],
            "entities_resolved": results["statistics"]["entities_resolved"],
            "processing_time": results["statistics"]["processing_time"],
            "resolution_rate": (results["statistics"]["entities_resolved"] / results["statistics"]["total_entities"]) * 100 if results["statistics"]["total_entities"] > 0 else 0,
        },
        "clusters": clusters_data,
        "mapping": results["mapping"],
        "statistics": results["statistics"],
    }
    
    with open(os.path.join(output_dir, "er_results.json"), 'w', encoding='utf-8') as f:
        json.dump(combined_results, f, indent=2, ensure_ascii=False)
    
    print("✓ Results saved successfully")
    print(f"   - Entity clusters: entity_clusters.json")
    print(f"   - Resolution mapping: resolution_mapping.json")
    print(f"   - Statistics: er_statistics.json")
    print(f"   - Combined results: er_results.json")

def main():
    """Main function to run entity resolution."""
    print_banner()
    
    # Get configuration
    config = get_config()
    
    # File paths
    entities_file = config["processing"]["entities_file"]
    relations_file = config["processing"]["relations_file"]
    
    # Check if input files exist
    if not os.path.exists(entities_file):
        print(f"✗ Entities file not found: {entities_file}")
        return
    
    if not os.path.exists(relations_file):
        print(f"✗ Relations file not found: {relations_file}")
        return
    
    try:
        # Load IE results
        ie_results = load_ie_results(entities_file, relations_file)
        
        # Run entity resolution
        er_results = run_entity_resolution(entities_file)
        
        # Analyze results
        analyze_results(er_results)
        
        # Save results
        save_results(er_results)
        
        print(f"\n🎉 Entity Resolution completed successfully!")
        print(f"📋 Ready for Stage 4: Knowledge Graph Assembly")
        
    except Exception as e:
        print(f"✗ Error during entity resolution: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

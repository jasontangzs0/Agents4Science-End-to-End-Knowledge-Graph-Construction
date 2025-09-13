#!/usr/bin/env python3
"""
Configuration for Knowledge Graph Assembly (KGA) system.
"""

# Processing Configuration
PROCESSING_CONFIG = {
    # Input files from previous stages
    "ontology_file": "../financial_ontology.json",
    "entities_file": "../information_extraction/extracted_entities.json",
    "relations_file": "../information_extraction/extracted_relations.json",
    "resolved_entities_file": "../entity_resolution/entity_clusters.json",
    "resolution_mapping_file": "../entity_resolution/resolution_mapping.json",
    
    # Processing settings
    "batch_size": 1000,  # Process entities/relations in batches
    "max_entities_per_batch": 5000,  # Maximum entities per batch
    "max_relations_per_batch": 2000,  # Maximum relations per batch
    
    # Progress reporting
    "progress_interval": 100,  # Report progress every 100 batches
}

# Graph Construction Configuration
GRAPH_CONFIG = {
    # Graph structure settings
    "include_entity_properties": True,  # Include entity properties as node attributes
    "include_relation_properties": True,  # Include relation properties as edge attributes
    "include_confidence_scores": True,  # Include confidence scores
    "include_document_references": True,  # Include document IDs where entities/relations were found
    
    # Node (Entity) settings
    "node_properties": [
        "concept_type",
        "confidence",
        "document_id",
        "start_position",
        "end_position",
        "extraction_method",
        "cluster_id",
        "canonical_form",
    ],
    
    # Edge (Relation) settings
    "edge_properties": [
        "relation_type",
        "confidence",
        "document_id",
        "start_position",
        "end_position",
        "extraction_method",
    ],
    
    # Graph filtering
    "min_entity_confidence": 0.3,  # Minimum confidence for entities
    "min_relation_confidence": 0.4,  # Minimum confidence for relations
    "exclude_common_phrases": True,  # Exclude very common phrases
    "common_phrase_threshold": 100,  # Entities appearing in >100 docs are considered common
}

# Storage Configuration
STORAGE_CONFIG = {
    # Output formats
    "output_formats": [
        "json",      # JSON format for analysis
        "graphml",   # GraphML for Gephi and other tools
        "gexf",      # GEXF for Gephi
        "neo4j",     # Neo4j database
    ],
    
    # JSON output settings
    "json_output": {
        "pretty_print": True,
        "include_metadata": True,
        "compress_output": False,
    },
    
    # GraphML output settings
    "graphml_output": {
        "include_attributes": True,
        "directed_graph": True,
        "node_labels": True,
        "edge_labels": True,
    },
    
    # GEXF output settings
    "gexf_output": {
        "include_attributes": True,
        "directed_graph": True,
        "node_labels": True,
        "edge_labels": True,
        "version": "1.3",
    },
    
    # Neo4j settings
    "neo4j": {
        "enabled": False,  # Set to True to enable Neo4j
        "uri": "bolt://localhost:7687",
        "username": "neo4j",
        "password": "password",
        "database": "financial_kg",
        "clear_database": True,  # Clear existing data before import
    },
}

# Graph Analysis Configuration
ANALYSIS_CONFIG = {
    # Basic statistics
    "calculate_statistics": True,
    "statistics_to_calculate": [
        "node_count",
        "edge_count",
        "connected_components",
        "average_degree",
        "degree_distribution",
        "clustering_coefficient",
        "diameter",
        "density",
    ],
    
    # Entity type analysis
    "entity_type_analysis": True,
    "relation_type_analysis": True,
    
    # Graph quality metrics
    "quality_metrics": [
        "coverage_ratio",
        "connectivity_ratio",
        "entity_resolution_ratio",
        "relation_coverage",
    ],
}

# Output Configuration
OUTPUT_CONFIG = {
    # Output directory
    "output_directory": ".",
    
    # File names
    "files": {
        "json_graph": "knowledge_graph.json",
        "graphml_file": "knowledge_graph.graphml",
        "gexf_file": "knowledge_graph.gexf",
        "statistics_file": "kg_statistics.json",
        "analysis_file": "kg_analysis.json",
        "metadata_file": "kg_metadata.json",
    },
    
    # Save intermediate results
    "save_intermediate": True,
    "intermediate_dir": "intermediate_results",
    
    # Backup settings
    "create_backup": True,
    "backup_dir": "backups",
}

# Quality Control Configuration
QUALITY_CONFIG = {
    # Data validation
    "validate_entities": True,
    "validate_relations": True,
    "validate_consistency": True,
    
    # Consistency checks
    "consistency_checks": [
        "entity_relation_consistency",  # Check if relations reference valid entities
        "confidence_threshold_check",   # Check confidence thresholds
        "duplicate_relation_check",     # Check for duplicate relations
        "circular_relation_check",      # Check for circular relations
    ],
    
    # Quality thresholds
    "min_graph_quality_score": 0.7,  # Minimum overall quality score
    "max_orphan_entities": 0.1,      # Maximum ratio of orphan entities
    "min_connected_components": 0.8,  # Minimum ratio of connected components
}

# Performance Configuration
PERFORMANCE_CONFIG = {
    # Memory management
    "use_memory_mapping": True,
    "chunk_size": 10000,  # Process in chunks for large datasets
    
    # Parallel processing
    "enable_parallel_processing": True,
    "num_workers": 4,
    
    # Caching
    "enable_caching": True,
    "cache_size": 1000,
    
    # Optimization
    "optimize_graph_structure": True,
    "remove_isolated_nodes": True,
    "merge_duplicate_edges": True,
}

def get_config():
    """Get the complete KGA configuration dictionary."""
    return {
        "processing": PROCESSING_CONFIG,
        "graph": GRAPH_CONFIG,
        "storage": STORAGE_CONFIG,
        "analysis": ANALYSIS_CONFIG,
        "output": OUTPUT_CONFIG,
        "quality": QUALITY_CONFIG,
        "performance": PERFORMANCE_CONFIG,
    }

def print_config():
    """Print the current configuration."""
    config = get_config()
    print("Knowledge Graph Assembly Configuration:")
    print("=" * 50)
    
    for section, settings in config.items():
        print(f"\n{section.upper()}:")
        for key, value in settings.items():
            if isinstance(value, dict):
                print(f"  {key}:")
                for subkey, subvalue in value.items():
                    print(f"    {subkey}: {subvalue}")
            elif isinstance(value, list):
                print(f"  {key}: {value}")
            else:
                print(f"  {key}: {value}")

if __name__ == "__main__":
    print_config()

#!/usr/bin/env python3
"""
Test script for Entity Resolution system.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from entity_resolver import EntityResolver
import json

def test_entity_resolution():
    """Test entity resolution on sample data."""
    
    print("Testing Entity Resolution System...")
    print("=" * 40)
    
    # Initialize resolver
    resolver = EntityResolver()
    
    # Test similarity calculation
    print("Testing similarity calculation...")
    test_pairs = [
        ("Apple Inc.", "Apple Corporation"),
        ("Apple", "apple"),
        ("Bank of America", "Bank of America Corp."),
        ("IRS", "Internal Revenue Service"),
        ("Microsoft", "MSFT"),
        ("Google", "Alphabet"),
    ]
    
    for text1, text2 in test_pairs:
        similarity = resolver.calculate_string_similarity(text1, text2)
        print(f"  '{text1}' vs '{text2}': {similarity:.3f}")
    
    # Test rule-based resolution
    print("\nTesting rule-based resolution...")
    from entity_resolver import Entity
    
    test_entities = [
        Entity("Apple Inc.", "ORGANIZATION", 0.9, 1, 0, 10, "rule_based"),
        Entity("Apple Corporation", "ORGANIZATION", 0.8, 2, 0, 15, "rule_based"),
        Entity("Apple", "ORGANIZATION", 0.7, 3, 0, 5, "rule_based"),
        Entity("Bank of America", "FINANCIAL_INSTITUTION", 0.9, 4, 0, 15, "rule_based"),
        Entity("Bank of America Corp.", "FINANCIAL_INSTITUTION", 0.8, 5, 0, 20, "rule_based"),
    ]
    
    rule_groups = resolver.apply_rule_based_resolution(test_entities)
    print(f"  Rule-based groups: {len(rule_groups)}")
    for canonical, entities in rule_groups.items():
        print(f"    '{canonical}': {len(entities)} entities")
        for entity in entities:
            print(f"      - {entity.text}")
    
    # Test clustering
    print("\nTesting entity clustering...")
    clusters = resolver.create_entity_clusters(test_entities)
    print(f"  Created {len(clusters)} clusters")
    
    for i, cluster in enumerate(clusters):
        print(f"    Cluster {i+1}: '{cluster.canonical_entity.text}' ({len(cluster.entities)} entities)")
        for entity in cluster.entities:
            print(f"      - {entity.text}")
    
    print("\n✓ Entity Resolution test completed successfully!")

if __name__ == "__main__":
    test_entity_resolution()

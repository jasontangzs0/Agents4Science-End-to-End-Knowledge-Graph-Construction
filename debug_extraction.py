#!/usr/bin/env python3
"""
Debug script to test relation and entity type extraction.
"""

import pandas as pd
import json
import re
from openrouter_llm_interaction import OpenRouterLLM

def extract_json_from_response(response):
    """Extract JSON from LLM response that might be wrapped in markdown."""
    # Try to find JSON in markdown code blocks
    json_match = re.search(r'```(?:json)?\s*(\[.*?\]|\{.*?\})\s*```', response, re.DOTALL)
    if json_match:
        return json_match.group(1).strip()
    
    # Look for JSON without code blocks
    json_match = re.search(r'(\[.*?\]|\{.*?\})', response, re.DOTALL)
    if json_match:
        return json_match.group(1).strip()
    
    return None

def debug_extraction():
    """Debug the extraction process to see what's happening."""
    
    print("🔍 Debugging Ontology Extraction")
    print("=" * 40)
    
    # Initialize LLM
    try:
        llm = OpenRouterLLM()
        print("✓ LLM initialized")
    except Exception as e:
        print(f"✗ LLM initialization failed: {e}")
        return
    
    # Load a small sample
    df = pd.read_json("hf://datasets/llamafactory/fiqa/train.json")
    sample_text = df.iloc[0]['instruction'] + " " + df.iloc[0]['output']
    
    print(f"Sample text: {sample_text[:200]}...")
    
    # Test concept extraction
    print("\n1. Testing concept extraction...")
    system_prompt = """Extract key financial concepts from the text. Return as JSON list of strings."""
    user_prompt = f"""Extract financial concepts from this text:

{sample_text[:1000]}

Return as JSON list of strings."""
    
    response = llm.simple_chat(user_prompt, system_prompt)
    print(f"Raw response: {response}")
    
    try:
        # Use the same JSON extraction method as the main script
        json_text = extract_json_from_response(response)
        if json_text:
            concepts = json.loads(json_text)
            print(f"✓ Parsed concepts: {concepts[:5]}")
        else:
            print("✗ Response not in JSON format")
            concepts = []
    except Exception as e:
        print(f"✗ JSON parsing error: {e}")
        concepts = []
    
    # Test relation extraction
    print("\n2. Testing relation extraction...")
    if len(concepts) >= 2:
        system_prompt = """Find relationships between financial concepts. Return as JSON list of objects with 'subject', 'relation', 'object' fields."""
        user_prompt = f"""Given these concepts: {', '.join(concepts[:5])}

Find relationships in this text:

{sample_text[:1000]}

Return as JSON list of relationship objects."""
        
        response = llm.simple_chat(user_prompt, system_prompt)
        print(f"Raw response: {response}")
        
        try:
            json_text = extract_json_from_response(response)
            if json_text:
                relations = json.loads(json_text)
                print(f"✓ Parsed relations: {relations}")
            else:
                print("✗ Response not in JSON format")
        except Exception as e:
            print(f"✗ JSON parsing error: {e}")
    
    # Test entity categorization
    print("\n3. Testing entity categorization...")
    if concepts:
        system_prompt = """Categorize financial concepts into entity types. Return as JSON object with entity types as keys and concept lists as values."""
        user_prompt = f"""Categorize these concepts: {', '.join(concepts[:5])}

Return as JSON object with entity types as keys and concept lists as values."""
        
        response = llm.simple_chat(user_prompt, system_prompt)
        print(f"Raw response: {response}")
        
        try:
            json_text = extract_json_from_response(response)
            if json_text:
                entity_types = json.loads(json_text)
                print(f"✓ Parsed entity types: {entity_types}")
            else:
                print("✗ Response not in JSON format")
        except Exception as e:
            print(f"✗ JSON parsing error: {e}")

if __name__ == "__main__":
    debug_extraction()

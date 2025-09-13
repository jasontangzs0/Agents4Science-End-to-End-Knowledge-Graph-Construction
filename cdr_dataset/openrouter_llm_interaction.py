import requests
import json
import os
from typing import Dict, List, Optional, Any

class OpenRouterLLM:
    """
    A class to interact with OpenRouter API using Llama 3.3 model.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the OpenRouter LLM client.
        
        Args:
            api_key: OpenRouter API key. If None, will try to get from environment variable OPENROUTER_API_KEY
        """
        self.api_key = api_key
        if not self.api_key:
            raise ValueError("API key is required. Set OPENROUTER_API_KEY environment variable or pass api_key parameter.")
        
        self.base_url = "https://openrouter.ai/api/v1"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        
        # Llama 3.3 model identifier on OpenRouter
        self.model = "meta-llama/llama-3.3-70b-instruct"
    
    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1000,
        top_p: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Send a chat completion request to OpenRouter.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content' keys
            temperature: Controls randomness (0.0 to 2.0)
            max_tokens: Maximum tokens to generate
            top_p: Nucleus sampling parameter
            frequency_penalty: Penalty for frequent tokens
            presence_penalty: Penalty for presence of tokens
            **kwargs: Additional parameters
            
        Returns:
            Dictionary containing the API response
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "frequency_penalty": frequency_penalty,
            "presence_penalty": presence_penalty,
            **kwargs
        }
        
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=30
            )
            response.raise_for_status()
            return response.json()
            
        except requests.exceptions.RequestException as e:
            print(f"Error making request: {e}")
            return {"error": str(e)}
    
    def simple_chat(self, user_message: str, system_message: str = None) -> str:
        """
        Simple chat interface for single user message.
        
        Args:
            user_message: The user's message
            system_message: Optional system message to set context
            
        Returns:
            The assistant's response as a string
        """
        messages = []
        
        if system_message:
            messages.append({"role": "system", "content": system_message})
        
        messages.append({"role": "user", "content": user_message})
        
        response = self.chat_completion(messages)
        
        if "error" in response:
            return f"Error: {response['error']}"
        
        try:
            return response["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            return f"Error parsing response: {e}"
    
    def get_available_models(self) -> List[Dict[str, Any]]:
        """
        Get list of available models from OpenRouter.
        
        Returns:
            List of model information dictionaries
        """
        try:
            response = requests.get(
                f"{self.base_url}/models",
                headers=self.headers,
                timeout=30
            )
            response.raise_for_status()
            return response.json().get("data", [])
            
        except requests.exceptions.RequestException as e:
            print(f"Error fetching models: {e}")
            return []
    
    def stream_chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1000,
        **kwargs
    ) -> None:
        """
        Stream chat completion for real-time response.
        
        Args:
            messages: List of message dictionaries
            temperature: Controls randomness
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            **kwargs
        }
        
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                json=payload,
                stream=True,
                timeout=30
            )
            response.raise_for_status()
            
            print("Streaming response:")
            for line in response.iter_lines():
                if line:
                    line = line.decode('utf-8')
                    if line.startswith('data: '):
                        data = line[6:]  # Remove 'data: ' prefix
                        if data.strip() == '[DONE]':
                            break
                        try:
                            json_data = json.loads(data)
                            if 'choices' in json_data and len(json_data['choices']) > 0:
                                delta = json_data['choices'][0].get('delta', {})
                                if 'content' in delta:
                                    print(delta['content'], end='', flush=True)
                        except json.JSONDecodeError:
                            continue
            print()  # New line after streaming
            
        except requests.exceptions.RequestException as e:
            print(f"Error streaming request: {e}")


def main():
    """
    Example usage of the OpenRouter LLM client.
    """
    # Initialize the client
    try:
        llm = OpenRouterLLM()
    except ValueError as e:
        print(f"Initialization error: {e}")
        print("Please set your OpenRouter API key:")
        print("export OPENROUTER_API_KEY='your-api-key-here'")
        return
    
    # Example 1: Simple chat
    print("=== Simple Chat Example ===")
    response = llm.simple_chat(
        "Explain quantum computing in simple terms.",
        "You are a helpful AI assistant that explains complex topics in simple, understandable language."
    )
    print(f"Response: {response}\n")
    
    # Example 2: Multi-turn conversation
    print("=== Multi-turn Conversation Example ===")
    messages = [
        {"role": "system", "content": "You are a helpful coding assistant."},
        {"role": "user", "content": "How do I create a Python class?"},
        {"role": "assistant", "content": "To create a Python class, you use the 'class' keyword followed by the class name and a colon. Here's a basic example:\n\nclass MyClass:\n    def __init__(self):\n        self.attribute = 'value'\n\n    def method(self):\n        return self.attribute"},
        {"role": "user", "content": "Can you show me how to add inheritance to that class?"}
    ]
    
    response = llm.chat_completion(messages)
    if "error" not in response:
        print(f"Response: {response['choices'][0]['message']['content']}\n")
    else:
        print(f"Error: {response['error']}\n")
    
    # Example 3: Get available models
    print("=== Available Models ===")
    models = llm.get_available_models()
    if models:
        print("Available models:")
        for model in models[:5]:  # Show first 5 models
            print(f"- {model.get('id', 'Unknown')}: {model.get('name', 'No description')}")
    else:
        print("Could not fetch available models.")
    
    # Example 4: Streaming response
    print("\n=== Streaming Response Example ===")
    streaming_messages = [
        {"role": "system", "content": "You are a creative storyteller."},
        {"role": "user", "content": "Tell me a short story about a robot learning to paint."}
    ]
    llm.stream_chat_completion(streaming_messages, max_tokens=500)


if __name__ == "__main__":
    main()

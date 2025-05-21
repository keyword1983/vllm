#!/usr/bin/env python3
# Test script for FFM reasoning parser with chat template simulation

import json
from typing import List, Dict, Any, Optional
from transformers import AutoTokenizer
from vllm.entrypoints.openai.protocol import ChatCompletionRequest, DeltaMessage
from vllm.reasoning import FFMReasoningParser

class MockMessage:
    """Mock message for testing"""
    def __init__(self, role: str, content: str):
        self.role = role
        self.content = content

class MockRequest:
    """Mock ChatCompletionRequest for testing"""
    def __init__(self, messages: List[Dict[str, str]], enable_thinking: bool = False):
        self.messages = [MockMessage(msg["role"], msg["content"]) for msg in messages]
        self.chat_template_kwargs = {"enable_thinking": enable_thinking}

def simulate_ffm_chat_template(messages: List[Dict[str, str]], enable_thinking: bool) -> str:
    """
    Simulate the FFM chat template behavior
    
    If enable_thinking is True, adds <think>\n after the user message
    If enable_thinking is False, adds <think>\n</think>\n after the user message
    """
    # This is a simplified simulation of how the chat template would format the messages
    formatted_prompt = ""
    
    for msg in messages:
        if msg["role"] == "system":
            formatted_prompt += f"<|im_start|>system\n{msg['content']}<|im_end|>\n"
        elif msg["role"] == "user":
            formatted_prompt += f"<|im_start|>user\n{msg['content']}<|im_end|>\n"
        elif msg["role"] == "assistant":
            formatted_prompt += f"<|im_start|>assistant\n{msg['content']}<|im_end|>\n"
    
    # Add the final assistant prompt
    formatted_prompt += "<|im_start|>assistant\n"
    
    # Simulate the chat template adding the thinking tags
    if enable_thinking:
        # When enable_thinking is True, only add the opening <think> tag
        formatted_prompt += "<think>\n"
    else:
        # When enable_thinking is False, add both opening and closing tags
        formatted_prompt += "<think>\n</think>\n"
    
    return formatted_prompt

def simulate_ffm_model_response(prompt: str, enable_thinking: bool) -> str:
    """
    Simulate the FFM model's response to the given prompt
    
    If enable_thinking is True, the model should generate reasoning content and </think>
    If enable_thinking is False, the model should just generate the response
    """
    # This is a simplified simulation of how the model would respond
    if enable_thinking:
        # Model generates reasoning content and </think> tag
        return "玉山是台灣最高峰，根據資料顯示高度為3,952公尺</think>玉山高度是3,952公尺，為台灣最高峰。"
    else:
        # Model just generates the response (the </think> is already in the prompt)
        return "玉山高度是3,952公尺，為台灣最高峰。"

def test_ffm_chat_flow(parser, messages: List[Dict[str, str]], enable_thinking: bool):
    """Test the full FFM chat flow with the reasoning parser"""
    # Create the request
    request = MockRequest(messages, enable_thinking)
    
    # 1. Simulate the chat template formatting
    formatted_prompt = simulate_ffm_chat_template(messages, enable_thinking)
    print(f"\n=== Chat Template Output (enable_thinking={enable_thinking}) ===")
    print(formatted_prompt)
    
    # 2. Simulate the model's response
    model_output = simulate_ffm_model_response(formatted_prompt, enable_thinking)
    print(f"\n=== Model Output ===")
    print(model_output)
    
    # 3. Parse the model output with the FFM parser
    reasoning_content, content = parser.extract_reasoning_content(model_output, request)
    print(f"\n=== Parser Results ===")
    print(f"Reasoning content: {repr(reasoning_content)}")
    print(f"Content: {repr(content)}")
    
    return {
        "formatted_prompt": formatted_prompt,
        "model_output": model_output,
        "reasoning_content": reasoning_content,
        "content": content
    }

def main():
    # Load a tokenizer that has <think> and </think> tokens
    try:
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen1.5-7B-Chat")
    except Exception as e:
        print(f"Error loading tokenizer: {e}")
        print("Using a simple mock tokenizer instead")
        
        # Create a simple mock tokenizer with the required tokens
        class MockTokenizer:
            def __init__(self):
                self.vocab = {"<think>": 100, "</think>": 101}
                
            def encode(self, text):
                # Very simple encoding for testing
                tokens = []
                if "<think>" in text:
                    tokens.append(100)
                if "</think>" in text:
                    tokens.append(101)
                # Add some dummy tokens for the text
                tokens.extend(range(200, 200 + len(text)))
                return tokens
                
            def get_vocab(self):
                return self.vocab
                
        tokenizer = MockTokenizer()
    
    # Create the FFM parser
    parser = FFMReasoningParser(tokenizer)
    
    print("===== Testing FFM Reasoning Parser with Chat Template Simulation =====")
    
    # Sample messages
    messages = [
        {
            "role": "system",
            "content": "你是一位台灣知識達人"
        },
        {
            "role": "user",
            "content": "玉山高度是幾公尺?"
        }
    ]
    
    # Test with enable_thinking=True
    print("\n\n----- Testing with enable_thinking=True -----")
    test_ffm_chat_flow(parser, messages, enable_thinking=True)
    
    # Test with enable_thinking=False
    print("\n\n----- Testing with enable_thinking=False -----")
    test_ffm_chat_flow(parser, messages, enable_thinking=False)
    
    print("\n===== Test completed =====")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# Test script for FFM reasoning parser

import sys
from typing import Optional
from transformers import AutoTokenizer
from vllm.entrypoints.openai.protocol import ChatCompletionRequest, DeltaMessage
from vllm.reasoning import FFMReasoningParser

class MockRequest:
    """Mock ChatCompletionRequest for testing"""
    def __init__(self, enable_thinking: bool = False):
        self.chat_template_kwargs = {"enable_thinking": enable_thinking}

def test_extract_reasoning_content(parser, model_output: str, enable_thinking: bool = False):
    """Test the extract_reasoning_content method"""
    request = MockRequest(enable_thinking=enable_thinking)
    reasoning_content, content = parser.extract_reasoning_content(model_output, request)
    
    print(f"\nTest extract_reasoning_content with enable_thinking={enable_thinking}")
    print(f"Input: {repr(model_output)}")
    print(f"Reasoning content: {repr(reasoning_content)}")
    print(f"Content: {repr(content)}")
    return reasoning_content, content

def test_extract_reasoning_content_streaming(
    parser, 
    previous_text: str, 
    delta_text: str,
    enable_thinking: bool = False
):
    """Test the extract_reasoning_content_streaming method"""
    request = MockRequest(enable_thinking=enable_thinking)
    current_text = previous_text + delta_text
    
    # Tokenize the texts
    previous_token_ids = parser.model_tokenizer.encode(previous_text)
    current_token_ids = parser.model_tokenizer.encode(current_text)
    delta_token_ids = current_token_ids[len(previous_token_ids):]
    
    result = parser.extract_reasoning_content_streaming(
        previous_text=previous_text,
        current_text=current_text,
        delta_text=delta_text,
        previous_token_ids=previous_token_ids,
        current_token_ids=current_token_ids,
        delta_token_ids=delta_token_ids,
        request=request
    )
    
    print(f"\nTest extract_reasoning_content_streaming with enable_thinking={enable_thinking}")
    print(f"Previous text: {repr(previous_text)}")
    print(f"Delta text: {repr(delta_text)}")
    print(f"Result: {result}")
    return result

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
    
    print("===== Testing FFM Reasoning Parser =====")
    
    # Test cases for extract_reasoning_content
    print("\n----- Testing extract_reasoning_content -----")
    
    # Case 1: No tags (enable_thinking=False)
    test_extract_reasoning_content(
        parser,
        "玉山高度是3,952公尺，為台灣最高峰。",
        enable_thinking=False
    )
    
    # Case 2: No tags (enable_thinking=True)
    test_extract_reasoning_content(
        parser,
        "玉山高度是3,952公尺，為台灣最高峰。",
        enable_thinking=True
    )
    
    # Case 3: Only </think> tag (enable_thinking=False)
    test_extract_reasoning_content(
        parser,
        "讓我查一下資料</think>玉山高度是3,952公尺，為台灣最高峰。",
        enable_thinking=False
    )
    
    # Case 4: Only </think> tag (enable_thinking=True)
    test_extract_reasoning_content(
        parser,
        "讓我查一下資料</think>玉山高度是3,952公尺，為台灣最高峰。",
        enable_thinking=True
    )
    
    # Case 5: Both <think> and </think> tags
    test_extract_reasoning_content(
        parser,
        "我需要回答關於玉山的高度<think>玉山是台灣最高峰，高度為3,952公尺</think>玉山高度是3,952公尺，為台灣最高峰。",
        enable_thinking=True
    )
    
    # Test cases for extract_reasoning_content_streaming
    print("\n----- Testing extract_reasoning_content_streaming -----")
    
    # Case 1: Streaming with no tags (enable_thinking=False)
    test_extract_reasoning_content_streaming(
        parser,
        previous_text="",
        delta_text="玉山高度是3,952公尺",
        enable_thinking=False
    )
    
    # Case 2: Streaming with </think> in delta (enable_thinking=True)
    test_extract_reasoning_content_streaming(
        parser,
        previous_text="讓我查一下資料",
        delta_text="</think>玉山高度是3,952公尺",
        enable_thinking=True
    )
    
    # Case 3: Streaming with </think> in delta (enable_thinking=False)
    test_extract_reasoning_content_streaming(
        parser,
        previous_text="讓我查一下資料",
        delta_text="</think>玉山高度是3,952公尺",
        enable_thinking=False
    )
    
    # Case 4: Streaming with <think> in previous and </think> in delta
    test_extract_reasoning_content_streaming(
        parser,
        previous_text="<think>玉山是台灣最高峰，高度為3,952公尺",
        delta_text="</think>玉山高度是3,952公尺",
        enable_thinking=True
    )
    
    print("\n===== Test completed =====")

if __name__ == "__main__":
    main()

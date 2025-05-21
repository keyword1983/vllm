# FFM Reasoning Parser for vLLM

This repository contains the implementation of a reasoning parser for the FFM model in vLLM. The parser is designed to handle the specific behavior of the FFM model, where the `<think>` tag is added to the input via the chat template.

## Overview

The FFM reasoning parser is based on the Qwen3 parser structure but with modifications to handle the specific behavior of the FFM model. It has the following key features:

1. Handles cases where `<think>` is in the input rather than the output
2. Uses the `enable_thinking` parameter from the request to determine how to handle the output
3. Maintains compatibility with the Qwen3 parser's default behavior

## Files

- `vllm/reasoning/ffm_reasoning_parser.py`: The implementation of the FFM reasoning parser
- `test_ffm_parser.py`: A simple test script to verify the parser's behavior
- `test_ffm_chat_template.py`: A more comprehensive test script that simulates the chat template behavior

## Running the Tests

### Basic Parser Test

This test verifies the basic functionality of the FFM reasoning parser:

```bash
python test_ffm_parser.py
```

The test will:
1. Create an instance of the FFM parser
2. Test various scenarios with different inputs and `enable_thinking` settings
3. Print the results to verify the parser's behavior

### Chat Template Simulation Test

This test simulates the chat template behavior of the FFM model:

```bash
python test_ffm_chat_template.py
```

The test will:
1. Simulate how the chat template formats messages with `<think>` tags
2. Simulate the model's response based on the `enable_thinking` parameter
3. Parse the simulated model output with the FFM parser
4. Print the results to verify the parser's behavior

## Expected Results

### With `enable_thinking=true`

When `enable_thinking` is set to `true`:
1. The chat template adds `<think>\n` after the user message
2. The model generates reasoning content and adds `</think>` when done
3. The parser extracts the reasoning content (from the beginning to `</think>`)
4. The parser extracts the regular content (after `</think>`)

### With `enable_thinking=false`

When `enable_thinking` is set to `false`:
1. The chat template adds `<think>\n</think>\n` after the user message
2. The model generates only the regular content
3. The parser treats the entire output as regular content

## Using the FFM Parser in vLLM

To use the FFM parser in vLLM, you need to:

1. Add the parser to `vllm/reasoning/__init__.py` (already done)
2. Start vLLM with the `--reasoning-parser ffm` parameter:

```bash
python -m vllm.entrypoints.openai.api_server \
  --model ffm-mists3.1-24b-r-32k-chat \
  --reasoning-parser ffm \
  ... other parameters ...
```

## API Usage

When using the OpenAI-compatible API, you can control the reasoning behavior with the `chat_template_kwargs.enable_thinking` parameter:

```json
{
  "model": "ffm-mists3.1-24b-r-32k-chat",
  "messages": [
    {
      "role": "system",
      "content": "你是一位台灣知識達人"
    },
    {
      "role": "user",
      "content": "玉山高度是幾公尺?"
    }
  ],
  "temperature": 0.6,
  "max_tokens": 1000,
  "stream": false,
  "chat_template_kwargs": {
    "enable_thinking": true
  }
}
```

Setting `enable_thinking` to `true` will enable reasoning, while setting it to `false` will disable reasoning.

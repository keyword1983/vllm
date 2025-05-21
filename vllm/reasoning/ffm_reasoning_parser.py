# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from typing import Optional, Union

from transformers import PreTrainedTokenizerBase

from vllm.entrypoints.openai.protocol import (ChatCompletionRequest,
                                              DeltaMessage)
from vllm.logger import init_logger
from vllm.reasoning import ReasoningParser, ReasoningParserManager

logger = init_logger(__name__)


@ReasoningParserManager.register_module("ffm")
class FFMReasoningParser(ReasoningParser):
    """
    Reasoning parser for the FFM model.

    The FFM model uses <think>...</think> tokens to denote reasoning text.
    Unlike some models, FFM doesn't generate the <think> tag in its output.
    Instead, the <think> tag is added to the input via the chat template:
    - If enable_thinking: false, the chat template adds <think>\n</think>\n after the user prompt
    - If enable_thinking: true, the chat template adds <think>\n after the user prompt
      (and expects the model to generate the content and </think>)
    
    This parser behaves like the Qwen3 parser (treating output as content by default)
    but with special handling for cases where <think> is in the input rather than the output.
    """

    def __init__(self, tokenizer: PreTrainedTokenizerBase):
        super().__init__(tokenizer)
        self.think_start_token = "<think>"
        self.think_end_token = "</think>"

        if not self.model_tokenizer:
            raise ValueError(
                "The model tokenizer must be passed to the ReasoningParser "
                "constructor during construction.")

        self.think_start_token_id = self.vocab.get(self.think_start_token)
        self.think_end_token_id = self.vocab.get(self.think_end_token)
        if (self.think_start_token_id is None
                or self.think_end_token_id is None):
            raise RuntimeError(
                "FFM reasoning parser could not locate think start/end "
                "tokens in the tokenizer!")

    def is_reasoning_end(self, input_ids: list[int]) -> bool:
        return self.think_end_token_id in input_ids

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        """
        Extract the content after the end tokens
        """
        if self.think_end_token_id not in input_ids[:-1]:
            return []
        else:
            return input_ids[input_ids.index(self.think_end_token_id) + 1:]

    def extract_reasoning_content_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: Optional[ChatCompletionRequest] = None,
    ) -> Union[DeltaMessage, None]:
        """
        Extract reasoning content from a delta message.
        Handles streaming output where previous + delta = current.
        Uses token IDs for faster processing.
        For text <think>abc</think>xyz:
        - 'abc' goes to reasoning_content
        - 'xyz' goes to content
        
        Special handling for FFM model where <think> may not be present in the output.
        Default behavior is like Qwen3 (treat as content unless both tags are found).
        """
        # Check if we can determine if reasoning was enabled from the request
        reasoning_enabled = False
        if request and hasattr(request, 'chat_template_kwargs') and request.chat_template_kwargs:
            # Try to get enable_thinking from chat_template_kwargs
            reasoning_enabled = request.chat_template_kwargs.get('enable_thinking', False)
            
        # Skip single special tokens
        if len(delta_token_ids) == 1 and (delta_token_ids[0] in [
                self.think_start_token_id, self.think_end_token_id
        ]):
            return None

        if self.think_start_token_id in previous_token_ids:
            if self.think_end_token_id in delta_token_ids:
                # <think> in previous, </think> in delta,
                # extract reasoning content
                end_index = delta_text.find(self.think_end_token)
                reasoning_content = delta_text[:end_index]
                content = delta_text[end_index + len(self.think_end_token):]
                return DeltaMessage(reasoning_content=reasoning_content,
                                    content=content if content else None)
            elif self.think_end_token_id in previous_token_ids:
                # <think> in previous, </think> in previous,
                # reasoning content continues
                return DeltaMessage(content=delta_text)
            else:
                # <think> in previous, no </think> in previous or delta,
                # reasoning content continues
                return DeltaMessage(reasoning_content=delta_text)
        elif self.think_start_token_id in delta_token_ids:
            if self.think_end_token_id in delta_token_ids:
                # <think> in delta, </think> in delta, extract reasoning content
                start_index = delta_text.find(self.think_start_token)
                end_index = delta_text.find(self.think_end_token)
                reasoning_content = delta_text[start_index +
                                               len(self.think_start_token
                                                   ):end_index]
                content = delta_text[end_index + len(self.think_end_token):]
                return DeltaMessage(reasoning_content=reasoning_content,
                                    content=content if content else None)
            else:
                # <think> in delta, no </think> in delta,
                # reasoning content continues
                return DeltaMessage(reasoning_content=delta_text)
        else:
            # Special handling for FFM model where <think> is in input, not output
            if self.think_end_token_id in delta_token_ids:
                # </think> in delta
                if reasoning_enabled:
                    # If reasoning is enabled, extract reasoning content and content
                    end_index = delta_text.find(self.think_end_token)
                    reasoning_content = delta_text[:end_index]
                    content = delta_text[end_index + len(self.think_end_token):]
                    return DeltaMessage(reasoning_content=reasoning_content,
                                        content=content if content else None)
                else:
                    # If reasoning is disabled but </think> appears, handle as regular content
                    # This might happen if the model generates </think> as regular text
                    parts = delta_text.split(self.think_end_token, 1)
                    return DeltaMessage(content=parts[0] + (parts[1] if len(parts) > 1 else ""))
            elif self.think_end_token_id in previous_token_ids:
                # </think> in previous, reasoning content ends
                return DeltaMessage(content=delta_text)
            else:
                # No <think> or </think> in previous or delta
                # Default to content (like Qwen3) rather than reasoning
                return DeltaMessage(content=delta_text)

    def extract_reasoning_content(
            self, model_output: str, request: ChatCompletionRequest
    ) -> tuple[Optional[str], Optional[str]]:
        """
        Extract reasoning content from the model output.

        For FFM model, the <think> tag may not be present in the output.
        Special handling for when only </think> is present.
        Default behavior is like Qwen3 (treat as content unless both tags are found).

        Returns:
            tuple[Optional[str], Optional[str]]: reasoning content and content
        """
        # Check if we can determine if reasoning was enabled from the request
        reasoning_enabled = False
        if hasattr(request, 'chat_template_kwargs') and request.chat_template_kwargs:
            # Try to get enable_thinking from chat_template_kwargs
            reasoning_enabled = request.chat_template_kwargs.get('enable_thinking', False)
        
        # Special case: If <think> is not in output but </think> is
        # This is the FFM model specific case where <think> is in the input
        if (self.think_start_token not in model_output 
                and self.think_end_token in model_output):
            
            # If we know reasoning was enabled, extract content from start to </think>
            if reasoning_enabled:
                # Extract reasoning content from the start until </think>
                reasoning_content, _, content = model_output.partition(self.think_end_token)
                final_content = content or None
                return reasoning_content, final_content
            else:
                # If reasoning was disabled but </think> appears, handle as regular content
                # This might happen if the model generates </think> as regular text
                parts = model_output.split(self.think_end_token, 1)
                if len(parts) > 1:
                    return None, parts[0] + parts[1]
                return None, model_output
            
        # Standard Qwen3 behavior for all other cases
        if (self.think_start_token not in model_output
                or self.think_end_token not in model_output):
            # If either tag is missing, treat as content (Qwen3 behavior)
            return None, model_output
            
        # Both tags are present, extract reasoning content
        parts = model_output.split(self.think_start_token, 1)
        prefix = parts[0]  # Content before the first <think>
        
        # Extract content between <think> and </think>
        remaining = parts[1]
        if self.think_end_token in remaining:
            think_parts = remaining.split(self.think_end_token, 1)
            reasoning_content = think_parts[0]
            suffix = think_parts[1] if len(think_parts) > 1 else ""
            
            # Combine prefix and suffix as content
            content = prefix + suffix if (prefix or suffix) else None
            return reasoning_content, content
        else:
            # If </think> is not found after <think>, treat all as content (Qwen3 behavior)
            return None, model_output

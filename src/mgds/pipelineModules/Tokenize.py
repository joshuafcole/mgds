from transformers import CLIPTokenizer, T5Tokenizer, T5TokenizerFast, GemmaTokenizer, LlamaTokenizer, Qwen2Tokenizer, LlamaTokenizerFast

from mgds.PipelineModule import PipelineModule
from mgds.pipelineModuleTypes.RandomAccessPipelineModule import RandomAccessPipelineModule
from mgds.util.tokenizerLock import tokenizer_lock

from typing import Callable

import os

# Opt-in diagnostics: set ``MGDS_TOKENIZE_DEBUG=N`` to print every Nth item's
# resolved caption text + token shape as it passes through tokenization. This is
# the earliest place the trigger word's presence can be confirmed in the data
# flow — if the trigger isn't in ``text`` here, LoadText returned '' or DropTags
# stripped it upstream, and no downstream token id can ever carry it.
try:
    _MGDS_TOK_DEBUG_EVERY = int(os.environ.get("MGDS_TOKENIZE_DEBUG", "0") or "0")
except ValueError:
    _MGDS_TOK_DEBUG_EVERY = 0
_mgds_tok_debug_counter = 0


class Tokenize(
    PipelineModule,
    RandomAccessPipelineModule,
):
    def __init__(
            self,
            in_name: str,
            tokens_out_name: str,
            mask_out_name: str,
            tokenizer: CLIPTokenizer | T5Tokenizer | T5TokenizerFast | GemmaTokenizer | LlamaTokenizer | LlamaTokenizerFast | Qwen2Tokenizer,
            max_token_length: int | None,
            format_text: str | None = None,
            additional_format_text_tokens: int | None = None,
            apply_chat_template: Callable | None = None,
            apply_chat_template_kwargs = {},
            expand_mask: int = 0,
    ):
        super(Tokenize, self).__init__()
        self.in_name = in_name
        self.tokens_out_name = tokens_out_name
        self.mask_out_name = mask_out_name
        self.tokenizer = tokenizer
        self.max_token_length = max_token_length
        self.format_text = format_text
        self.apply_chat_template = apply_chat_template
        self.apply_chat_template_kwargs = apply_chat_template_kwargs
        self.additional_format_text_tokens = additional_format_text_tokens
        self.expand_mask = expand_mask

    def length(self) -> int:
        return self._get_previous_length(self.in_name)

    def get_inputs(self) -> list[str]:
        return [self.in_name]

    def get_outputs(self) -> list[str]:
        return [self.tokens_out_name, self.mask_out_name]

    def get_item(self, variation: int, index: int, requested_name: str = None) -> dict:
        text = self._get_previous_item(variation, self.in_name, index)

        max_length = self.max_token_length

        if self.format_text is not None:
            text = self.format_text.format(text)
            max_length += self.additional_format_text_tokens

        if self.apply_chat_template is not None:
            messages = self.apply_chat_template(text)
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                **self.apply_chat_template_kwargs,
            )

        # Held across the whole encode, not just the padding/truncation setup: the
        # collision is between one thread installing the strategy and another
        # already inside encode, so locking only the mutation would not close it.
        # DiskCache runs this module on `dataloader_threads` workers.
        with tokenizer_lock(self.tokenizer):
            tokenizer_output = self.tokenizer(
                text,
                padding='max_length',
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )

        tokens = tokenizer_output.input_ids.to(self.pipeline.device)
        mask = tokenizer_output.attention_mask.to(self.pipeline.device)

        tokens = tokens.squeeze(dim=0)
        mask = mask.squeeze(dim=0)

        if _MGDS_TOK_DEBUG_EVERY > 0:
            global _mgds_tok_debug_counter
            _mgds_tok_debug_counter += 1
            if _mgds_tok_debug_counter % _MGDS_TOK_DEBUG_EVERY == 0:
                snippet = (text or "").replace("\n", "\\n")[:200]
                print(
                    f"[MGDS-TOK] out={self.tokens_out_name} idx={index} "
                    f"non_pad={int((mask != 0).sum())} len={tokens.shape[-1]} "
                    f"text='{snippet}'",
                    flush=True,
                )

        #unmask n tokens:
        if self.expand_mask > 0:
            masked_idx = (mask == 0).nonzero(as_tuple=True)[0]
            mask[masked_idx[:self.expand_mask]] = 1 #dtype is long

        return {
            self.tokens_out_name: tokens,
            self.mask_out_name: mask,
        }

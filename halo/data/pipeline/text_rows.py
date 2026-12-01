"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
from transformers import PreTrainedTokenizer, PreTrainedTokenizerBase

from halo.data.chat_render import (
    close_final_assistant_turn,
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_rendered_batch,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
    resolve_row_tools,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.env import env_int
from halo.models.introspection.context_window import is_bounded_length

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def build_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Row map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the typed
    rejection row for empty text. ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split``
    keeps it, ``bfd`` drops it)."""
    eos_id = tokenizer.eos_token_id

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return build_rejection_row()
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        add_eos = append_eos and eos_id is not None
        # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
        if truncate:
            cap = max_length - 1 if add_eos else max_length
            if len(ids) > cap:
                ids = ids[:cap]
        if add_eos:
            ids = ids + [eos_id]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return process_row



def resolve_tokenize_batch_size() -> int:
    """Rows per batched tokenization call (``HALO_TOKENIZE_BATCH_SIZE``, default 1024; <= 1 disables batching)."""
    return env_int("HALO_TOKENIZE_BATCH_SIZE", 1024)


def _encode_raw_text_batch(tokenizer: PreTrainedTokenizer, texts: list[str]) -> list[list[int]]:
    """Encode raw documents without special tokens in one Rust call for HF tokenizers, falling back for mocks."""
    if not texts:
        return []
    if issubclass(type(tokenizer), PreTrainedTokenizerBase):
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is not None and hasattr(backend, "encode_batch_fast") and not getattr(tokenizer, "split_special_tokens", False):
            backend.no_padding()
            backend.no_truncation()
            return [enc.ids for enc in backend.encode_batch_fast(texts, add_special_tokens=False)]
        return tokenizer(
            texts,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]
    return [list(tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]) for text in texts]


def _lists_to_arrow_token_table(
    input_ids_list: list[list[int]],
    *,
    include_attention_mask: bool = True,
    labels_list: list[list[int]] | None = None,
) -> pa.Table:
    """Pack token sequences directly into a typed Arrow table: int32 ``input_ids``/``labels`` and zero-Python-list
    int8 ``attention_mask``, preserving schema even on an empty all-rejected batch."""
    n = len(input_ids_list)
    if n == 0:
        columns: dict[str, pa.Array] = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
        if include_attention_mask:
            columns["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
        if labels_list is not None:
            columns["labels"] = pa.array([], type=pa.list_(pa.int32()))
        return pa.table(columns)

    ids_arr = pa.array(input_ids_list, type=pa.list_(pa.int32()))
    columns = {"input_ids": ids_arr}
    if include_attention_mask:
        pa_offsets = ids_arr.offsets
        total = int(pa_offsets[-1].as_py())
        columns["attention_mask"] = pa.ListArray.from_arrays(pa_offsets, pa.array(np.ones(total, dtype=np.int8), type=pa.int8()))
    if labels_list is not None:
        columns["labels"] = pa.array(labels_list, type=pa.list_(pa.int32()))
    return pa.table(columns)


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    *,
    include_attention_mask: bool = True,
) -> Callable[[dict[str, list[Any]]], pa.Table]:
    """Batched raw-text processor: drops empty documents in-place, encodes in one Rust batch, truncates/appends EOS,
    and emits a typed Arrow table directly."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    cap = max_length - 1 if add_eos else max_length

    def process_batch(batch: dict[str, list[Any]]) -> pa.Table:
        raw_texts = batch.get(text_field) or []
        valid_texts = [text for text in raw_texts if isinstance(text, str) and text]
        if not valid_texts:
            return _lists_to_arrow_token_table([], include_attention_mask=include_attention_mask)
        encoded_ids = _encode_raw_text_batch(tokenizer, valid_texts)
        kept: list[list[int]] = []
        for ids in encoded_ids:
            if truncate and len(ids) > cap:
                ids = ids[:cap]
            if add_eos:
                ids = [*ids, eos_id]
            kept.append(ids)
        return _lists_to_arrow_token_table(kept, include_attention_mask=include_attention_mask)

    return process_batch


def build_chat_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
    include_attention_mask: bool = True,
    label_builder: Callable[[list[int]], list[int]] | None = None,
) -> Callable[[dict[str, list[Any]]], pa.Table]:
    """Batched chat processor: renders conversations through :func:`render_conversation`, tokenizes the batch in one
    Rust call, closes open final turns, drops rows over ``max_length`` in-place, and optionally bakes labels."""
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    extra_fields = tuple(f for f in (tools_field, reasoning_effort_field) if f)
    # Partials keep every output-affecting knob visible to map_cache_key's closure fingerprinter.
    render_conv = functools.partial(
        render_conversation, tokenizer=tokenizer, add_generation_prompt=add_generation_prompt, **knobs
    )

    def process_batch(batch: dict[str, list[Any]]) -> pa.Table:
        conv_col = batch[conversation_field]
        n = len(conv_col)
        if n == 0:
            return _lists_to_arrow_token_table(
                [], include_attention_mask=include_attention_mask, labels_list=[] if label_builder else None
            )
        extra_cols = {field: batch[field] for field in extra_fields if field in batch}
        conversations: list[list[dict[str, Any]]] = []
        rendered_texts: list[str] = []
        with_tools_flags: list[bool] = []
        for i in range(n):
            row: dict[str, Any] = {conversation_field: conv_col[i]}
            for field, col in extra_cols.items():
                row[field] = col[i]
            conversation = resolve_json_value(row[conversation_field])
            if add_generation_prompt:
                conversation = conversation[:-1]
            conversations.append(conversation)
            rendered_texts.append(render_conv(conversation=conversation, row=row))
            if not add_generation_prompt:
                with_tools_flags.append(resolve_row_tools(row, tools_field) is not None)

        id_batches = tokenize_rendered_batch(
            tokenizer, rendered_texts, for_generation=add_generation_prompt, truncation=False, padding=False
        )
        kept_ids: list[list[int]] = []
        kept_labels: list[list[int]] | None = [] if label_builder is not None else None
        for i, ids in enumerate(id_batches):
            if not add_generation_prompt:
                encoded = {"input_ids": ids}
                close_final_assistant_turn(
                    encoded, conversations[i], tokenizer, eos_token_ids, with_tools=with_tools_flags[i]
                )
                ids = encoded["input_ids"]
            if len(ids) > max_length:
                continue
            kept_ids.append(ids)
            if kept_labels is not None:
                kept_labels.append(label_builder(ids))

        return _lists_to_arrow_token_table(
            kept_ids, include_attention_mask=include_attention_mask, labels_list=kept_labels
        )

    return process_batch

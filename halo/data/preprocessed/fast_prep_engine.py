"""Zero-copy Arrow + gigatoken Rust text tokenization, OpenMP C exact BFD packing, and direct Parquet loading.

Every fast path preserves bit-exact token IDs, row boundaries, and packing order against the reference HuggingFace +
TRL pipeline, guarded by opt-out environment flags:

- ``HALO_FAST_TEXT_TOKENIZE`` (default ``1``): zero-copy Arrow -> Awkward -> ``gigatoken.encode_batch`` -> OpenMP C
  EOS/truncation for raw-text mode after a live equivalence probe against the passed HF tokenizer.
- ``HALO_FAST_PACK`` (default ``1``): OpenMP C exact ``_pack_bfd`` (``bfd`` / ``bfd_split``) across 1,000-row batches.
- ``HALO_FAST_PARQUET_LOAD`` (default ``1``): direct ``pyarrow.parquet.read_table`` into ``InMemoryTable`` for single
  local ``.parquet`` files.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import weakref
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict
from datasets.table import InMemoryTable, MemoryMappedTable
from datasets.utils.py_utils import asdict as hf_asdict

from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.vlm_detection import VLM_IMAGE_COLUMNS
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy

try:
    import awkward as ak
except ImportError:
    ak = None

try:
    import gigatoken
except ImportError:
    gigatoken = None

try:
    import tokenizers as _hf_tokenizers
except ImportError:
    _hf_tokenizers = None

logger = logging.getLogger(__name__)

_MIN_FAST_TEXT_ROWS = 64
_PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)

_C_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif


void concat_string_chunks(
    const uint64_t* src_data_ptrs,
    const uint64_t* src_off_ptrs,
    const int64_t* chunk_rows,
    const int64_t* chunk_row_offsets,
    const int64_t* chunk_byte_offsets,
    const int64_t* chunk_base_bytes,
    const int32_t* chunk_is_large,
    int64_t n_chunks,
    int64_t* out_offs,
    uint8_t* out_data,
    int n_threads
) {
    out_offs[0] = 0;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
    for (int64_t c = 0; c < n_chunks; c++) {
        int64_t r0 = chunk_row_offsets[c];
        int64_t nr = chunk_rows[c];
        int64_t b0 = chunk_byte_offsets[c];
        int64_t base_b = chunk_base_bytes[c];
        const uint8_t* sdata = (const uint8_t*)(uintptr_t)src_data_ptrs[c];
        int64_t chunk_nbytes = 0;
        if (chunk_is_large[c]) {
            const int64_t* so = (const int64_t*)(uintptr_t)src_off_ptrs[c];
            chunk_nbytes = so[nr] - so[0];
            for (int64_t i = 0; i < nr; i++) {
                out_offs[r0 + i + 1] = b0 + (so[i + 1] - base_b);
            }
        } else {
            const int32_t* so = (const int32_t*)(uintptr_t)src_off_ptrs[c];
            chunk_nbytes = (int64_t)so[nr] - (int64_t)so[0];
            for (int64_t i = 0; i < nr; i++) {
                out_offs[r0 + i + 1] = b0 + ((int64_t)so[i + 1] - base_b);
            }
        }
        if (chunk_nbytes > 0) {
            memcpy(out_data + b0, sdata + base_b, (size_t)chunk_nbytes);
        }
    }
}

int64_t append_eos_trunc_i32(
    const uint32_t* in_vals,
    const int64_t* in_offs,
    int64_t n_rows,
    int32_t eos_id,
    int32_t add_eos,
    int32_t cap,
    int32_t* out_vals,
    int64_t* out_offs,
    int n_threads
) {
    out_offs[0] = 0;
    for (int64_t i = 0; i < n_rows; i++) {
        int64_t len = in_offs[i + 1] - in_offs[i];
        if (cap >= 0 && len > (int64_t)cap) len = (int64_t)cap;
        out_offs[i + 1] = out_offs[i] + len + (add_eos ? 1 : 0);
    }
    int64_t total = out_offs[n_rows];
    if (out_vals == NULL) return total;

    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int64_t i = 0; i < n_rows; i++) {
        int64_t src_start = in_offs[i];
        int64_t len = in_offs[i + 1] - src_start;
        if (cap >= 0 && len > (int64_t)cap) len = (int64_t)cap;
        int64_t dst_start = out_offs[i];
        if (len > 0) {
            memcpy(out_vals + dst_start, in_vals + src_start, (size_t)len * sizeof(int32_t));
        }
        if (add_eos) {
            out_vals[dst_start + len] = eos_id;
        }
    }
    return total;
}

void append_eos_no_trunc_i32(
    const uint32_t* in_vals,
    const int64_t* in_offs,
    int64_t n_rows,
    int32_t eos_id,
    int32_t add_eos,
    int32_t* out_vals,
    int32_t* out_offs_i32,
    int n_threads
) {
    out_offs_i32[0] = 0;
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int64_t i = 0; i < n_rows; i++) {
        int64_t src_start = in_offs[i];
        int64_t len = in_offs[i + 1] - src_start;
        int64_t dst_start = src_start + (add_eos ? i : 0);
        out_offs_i32[i + 1] = (int32_t)(dst_start + len + (add_eos ? 1 : 0));
        if (len > 0) {
            memcpy(out_vals + dst_start, in_vals + src_start, (size_t)len * sizeof(int32_t));
        }
        if (add_eos) {
            out_vals[dst_start + len] = eos_id;
        }
    }
}

typedef struct {
    int32_t n_bins;
    int32_t n_frags;
    int64_t total_tokens;
    int32_t* frag_src_start_lo; /* offset relative to chunk base */
    int64_t* frag_src_start;    /* absolute token offset in input column */
    int32_t* frag_len;
    uint8_t* frag_has_eos;      /* 1 iff this fragment ends with an injected EOS token */
    int32_t* order_frags;       /* flattened bin member fragment indices */
    int32_t* bin_frag_counts;   /* number of fragments per bin */
    int32_t* bin_tok_lens;      /* total tokens per bin */
} ChunkPackResult;

static inline void seg_update(int32_t* tree, int32_t size, int32_t pos, int32_t val) {
    int32_t p = size + pos;
    tree[p] = val;
    for (p >>= 1; p >= 1; p >>= 1) {
        int32_t a = tree[p << 1];
        int32_t b = tree[(p << 1) | 1];
        tree[p] = a < b ? a : b;
    }
}

static inline int32_t seg_query(const int32_t* tree, int32_t size, int32_t l_val, int32_t r_val, int32_t inf) {
    int32_t l = size + l_val;
    int32_t r = size + r_val;
    int32_t res = inf;
    while (l <= r) {
        if (l & 1) {
            if (tree[l] < res) res = tree[l];
            l++;
        }
        if (!(r & 1)) {
            if (tree[r] < res) res = tree[r];
            r--;
        }
        l >>= 1;
        r >>= 1;
    }
    return res;
}

static int pack_one_chunk(
    const int64_t* in_offs,
    int64_t row_start,
    int64_t row_end,
    int32_t seq_length,
    int32_t split_mode,
    int32_t add_eos,
    ChunkPackResult* out
) {
    /* 1. Count fragments */
    int32_t n_frags = 0;
    for (int64_t r = row_start; r < row_end; r++) {
        int64_t L = (in_offs[r + 1] - in_offs[r]) + (add_eos ? 1 : 0);
        if (L <= 0) continue;
        if (split_mode) {
            n_frags += (int32_t)((L + seq_length - 1) / seq_length);
        } else {
            n_frags += 1;
        }
    }
    out->n_frags = n_frags;
    if (n_frags == 0) {
        out->n_bins = 0;
        out->total_tokens = 0;
        out->frag_src_start = NULL;
        out->frag_len = NULL;
        out->frag_has_eos = NULL;
        out->order_frags = NULL;
        out->bin_frag_counts = NULL;
        out->bin_tok_lens = NULL;
        return 0;
    }

    int64_t* f_start = (int64_t*)malloc((size_t)n_frags * sizeof(int64_t));
    int32_t* f_len = (int32_t*)malloc((size_t)n_frags * sizeof(int32_t));
    uint8_t* f_eos = (uint8_t*)malloc((size_t)n_frags * sizeof(uint8_t));
    int32_t* counts = (int32_t*)calloc((size_t)(seq_length + 1), sizeof(int32_t));
    int32_t* sorted_idx = (int32_t*)malloc((size_t)n_frags * sizeof(int32_t));
    if (!f_start || !f_len || !f_eos || !counts || !sorted_idx) return -1;

    int32_t fi = 0;
    int64_t total_toks = 0;
    for (int64_t r = row_start; r < row_end; r++) {
        int64_t base = in_offs[r];
        int64_t raw_L = in_offs[r + 1] - base;
        int64_t L = raw_L + (add_eos ? 1 : 0);
        if (L <= 0) continue;
        if (split_mode) {
            int64_t pos = 0;
            while (pos < L) {
                int32_t chunk = (int32_t)((L - pos) > seq_length ? seq_length : (L - pos));
                f_start[fi] = base + pos;
                f_len[fi] = chunk;
                f_eos[fi] = (add_eos && (pos + chunk == L)) ? 1 : 0;
                counts[chunk]++;
                total_toks += chunk;
                fi++;
                pos += chunk;
            }
        } else {
            int32_t chunk = (int32_t)(L > seq_length ? seq_length : L);
            f_start[fi] = base;
            f_len[fi] = chunk;
            f_eos[fi] = (add_eos && (chunk == L)) ? 1 : 0;
            counts[chunk]++;
            total_toks += chunk;
            fi++;
        }
    }

    /* Stable descending counting sort by length (ties preserve ascending fragment index, matching pyarrow sort) */
    int32_t* bucket_pos = (int32_t*)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    if (!bucket_pos) return -1;
    int32_t acc = 0;
    for (int32_t s = seq_length; s >= 1; s--) {
        bucket_pos[s] = acc;
        acc += counts[s];
    }
    for (int32_t i = 0; i < n_frags; i++) {
        int32_t l = f_len[i];
        sorted_idx[bucket_pos[l]++] = i;
    }
    free(counts);
    free(bucket_pos);

    /* Segment tree for exact Best-Fit Decreasing with FIFO queue per remaining space */
    int32_t p2 = 1;
    while (p2 <= seq_length) p2 <<= 1;
    int32_t inf = seq_length + 1;
    int32_t* tree = (int32_t*)malloc((size_t)(2 * p2) * sizeof(int32_t));
    int32_t* q_head = (int32_t*)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    int32_t* q_tail = (int32_t*)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    int32_t* bin_next_q = (int32_t*)malloc((size_t)n_frags * sizeof(int32_t));
    int32_t* bin_item_head = (int32_t*)malloc((size_t)n_frags * sizeof(int32_t));
    int32_t* bin_item_tail = (int32_t*)malloc((size_t)n_frags * sizeof(int32_t));
    int32_t* bin_frag_cnt = (int32_t*)malloc((size_t)n_frags * sizeof(int32_t));
    int32_t* bin_tok_len = (int32_t*)malloc((size_t)n_frags * sizeof(int32_t));
    int32_t* item_next = (int32_t*)malloc((size_t)n_frags * sizeof(int32_t));
    if (!tree || !q_head || !q_tail || !bin_next_q || !bin_item_head || !bin_item_tail ||
        !bin_frag_cnt || !bin_tok_len || !item_next) return -1;

    for (int32_t i = 0; i < 2 * p2; i++) tree[i] = inf;
    for (int32_t i = 0; i <= seq_length; i++) { q_head[i] = -1; q_tail[i] = -1; }
    seg_update(tree, p2, seq_length, seq_length);

    int32_t n_bins = 0;
    for (int32_t k = 0; k < n_frags; k++) {
        int32_t idx = sorted_idx[k];
        int32_t length = f_len[idx];
        int32_t space = seg_query(tree, p2, length, seq_length, inf);
        int32_t b;
        if (space < seq_length) {
            b = q_head[space];
            q_head[space] = bin_next_q[b];
            if (q_head[space] == -1) {
                q_tail[space] = -1;
                seg_update(tree, p2, space, inf);
            }
        } else {
            b = n_bins++;
            bin_item_head[b] = -1;
            bin_item_tail[b] = -1;
            bin_frag_cnt[b] = 0;
            bin_tok_len[b] = 0;
        }
        item_next[idx] = -1;
        if (bin_item_tail[b] == -1) {
            bin_item_head[b] = idx;
            bin_item_tail[b] = idx;
        } else {
            item_next[bin_item_tail[b]] = idx;
            bin_item_tail[b] = idx;
        }
        bin_frag_cnt[b]++;
        bin_tok_len[b] += length;

        int32_t rem = space - length;
        if (rem > 0) {
            bin_next_q[b] = -1;
            if (q_tail[rem] == -1) {
                q_head[rem] = b;
                q_tail[rem] = b;
                seg_update(tree, p2, rem, rem);
            } else {
                bin_next_q[q_tail[rem]] = b;
                q_tail[rem] = b;
            }
        }
    }

    int32_t* order_frags = (int32_t*)malloc((size_t)n_frags * sizeof(int32_t));
    int32_t* out_fcnt = (int32_t*)malloc((size_t)n_bins * sizeof(int32_t));
    int32_t* out_tlen = (int32_t*)malloc((size_t)n_bins * sizeof(int32_t));
    if (!order_frags || !out_fcnt || !out_tlen) return -1;

    int32_t pos = 0;
    for (int32_t b = 0; b < n_bins; b++) {
        out_fcnt[b] = bin_frag_cnt[b];
        out_tlen[b] = bin_tok_len[b];
        for (int32_t cur = bin_item_head[b]; cur != -1; cur = item_next[cur]) {
            order_frags[pos++] = cur;
        }
    }

    free(sorted_idx);
    free(tree);
    free(q_head);
    free(q_tail);
    free(bin_next_q);
    free(bin_item_head);
    free(bin_item_tail);
    free(bin_frag_cnt);
    free(bin_tok_len);
    free(item_next);

    out->n_bins = n_bins;
    out->total_tokens = total_toks;
    out->frag_src_start = f_start;
    out->frag_len = f_len;
    out->frag_has_eos = f_eos;
    out->order_frags = order_frags;
    out->bin_frag_counts = out_fcnt;
    out->bin_tok_lens = out_tlen;
    return 0;
}

typedef struct {
    int64_t n_chunks;
    int64_t total_bins;
    int64_t total_frags;
    int64_t total_tokens;
    int64_t* chunk_bin_offs;
    int64_t* chunk_frag_offs;
    int64_t* chunk_tok_offs;
    ChunkPackResult* chunks;
} PackPlan;

PackPlan* bfd_plan_create_ex(
    const int64_t* in_offs,
    int64_t n_rows,
    int32_t batch_rows,
    int32_t seq_length,
    int32_t split_mode,
    int32_t add_eos,
    int n_threads,
    int64_t* out_meta /* [3]: total_bins, total_frags, total_tokens */
) {
    int64_t n_chunks = (n_rows + batch_rows - 1) / batch_rows;
    PackPlan* plan = (PackPlan*)calloc(1, sizeof(PackPlan));
    if (!plan) return NULL;
    plan->n_chunks = n_chunks;
    plan->chunks = (ChunkPackResult*)calloc((size_t)n_chunks, sizeof(ChunkPackResult));
    plan->chunk_bin_offs = (int64_t*)malloc((size_t)(n_chunks + 1) * sizeof(int64_t));
    plan->chunk_frag_offs = (int64_t*)malloc((size_t)(n_chunks + 1) * sizeof(int64_t));
    plan->chunk_tok_offs = (int64_t*)malloc((size_t)(n_chunks + 1) * sizeof(int64_t));
    if (!plan->chunks || !plan->chunk_bin_offs || !plan->chunk_frag_offs || !plan->chunk_tok_offs) return NULL;

    int err = 0;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
    for (int64_t c = 0; c < n_chunks; c++) {
        int64_t r0 = c * batch_rows;
        int64_t r1 = r0 + batch_rows;
        if (r1 > n_rows) r1 = n_rows;
        if (pack_one_chunk(in_offs, r0, r1, seq_length, split_mode, add_eos, &plan->chunks[c]) != 0) {
            #pragma omp atomic write
            err = 1;
        }
    }
    if (err) return NULL;

    plan->chunk_bin_offs[0] = 0;
    plan->chunk_frag_offs[0] = 0;
    plan->chunk_tok_offs[0] = 0;
    for (int64_t c = 0; c < n_chunks; c++) {
        plan->chunk_bin_offs[c + 1] = plan->chunk_bin_offs[c] + plan->chunks[c].n_bins;
        plan->chunk_frag_offs[c + 1] = plan->chunk_frag_offs[c] + plan->chunks[c].n_frags;
        plan->chunk_tok_offs[c + 1] = plan->chunk_tok_offs[c] + plan->chunks[c].total_tokens;
    }
    plan->total_bins = plan->chunk_bin_offs[n_chunks];
    plan->total_frags = plan->chunk_frag_offs[n_chunks];
    plan->total_tokens = plan->chunk_tok_offs[n_chunks];
    out_meta[0] = plan->total_bins;
    out_meta[1] = plan->total_frags;
    out_meta[2] = plan->total_tokens;
    return plan;
}

PackPlan* bfd_plan_create(
    const int64_t* in_offs,
    int64_t n_rows,
    int32_t batch_rows,
    int32_t seq_length,
    int32_t split_mode,
    int n_threads,
    int64_t* out_meta
) {
    return bfd_plan_create_ex(in_offs, n_rows, batch_rows, seq_length, split_mode, 0, n_threads, out_meta);
}

void bfd_plan_materialize_meta(
    const PackPlan* plan,
    int64_t* out_tok_offs,      /* [total_bins + 1] */
    int32_t* out_seqlen_offs,   /* [total_bins + 1] */
    int32_t* out_seqlen_vals,   /* [total_frags] */
    int n_threads
) {
    out_tok_offs[0] = 0;
    out_seqlen_offs[0] = 0;
    int64_t n_chunks = plan->n_chunks;
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int64_t c = 0; c < n_chunks; c++) {
        const ChunkPackResult* ch = &plan->chunks[c];
        int64_t b0 = plan->chunk_bin_offs[c];
        int64_t t_acc = plan->chunk_tok_offs[c];
        int32_t f_acc = (int32_t)plan->chunk_frag_offs[c];
        for (int32_t b = 0; b < ch->n_bins; b++) {
            t_acc += ch->bin_tok_lens[b];
            f_acc += ch->bin_frag_counts[b];
            out_tok_offs[b0 + b + 1] = t_acc;
            out_seqlen_offs[b0 + b + 1] = f_acc;
        }
        int64_t f0 = plan->chunk_frag_offs[c];
        for (int32_t i = 0; i < ch->n_frags; i++) {
            out_seqlen_vals[f0 + i] = ch->frag_len[ch->order_frags[i]];
        }
    }
}

void bfd_plan_gather_column(
    const PackPlan* plan,
    const uint8_t* src_vals,
    uint8_t* dst_vals,
    int32_t elem_bytes,
    int n_threads
) {
    int64_t n_chunks = plan->n_chunks;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
    for (int64_t c = 0; c < n_chunks; c++) {
        const ChunkPackResult* ch = &plan->chunks[c];
        int64_t dst_pos = plan->chunk_tok_offs[c];
        for (int32_t i = 0; i < ch->n_frags; i++) {
            int32_t fi = ch->order_frags[i];
            int64_t src_pos = ch->frag_src_start[fi];
            int32_t len = ch->frag_len[fi];
            memcpy(
                dst_vals + dst_pos * (int64_t)elem_bytes,
                src_vals + src_pos * (int64_t)elem_bytes,
                (size_t)len * (size_t)elem_bytes
            );
            dst_pos += len;
        }
    }
}

void bfd_plan_gather_u32_with_eos_i32(
    const PackPlan* plan,
    const uint32_t* raw_vals,
    int32_t eos_id,
    int32_t* dst_vals,
    int n_threads
) {
    int64_t n_chunks = plan->n_chunks;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
    for (int64_t c = 0; c < n_chunks; c++) {
        const ChunkPackResult* ch = &plan->chunks[c];
        int64_t dst_pos = plan->chunk_tok_offs[c];
        for (int32_t i = 0; i < ch->n_frags; i++) {
            int32_t fi = ch->order_frags[i];
            int64_t src_pos = ch->frag_src_start[fi];
            int32_t len = ch->frag_len[fi];
            uint8_t has_eos = ch->frag_has_eos ? ch->frag_has_eos[fi] : 0;
            int32_t copy_len = len - (int32_t)has_eos;
            if (copy_len > 0) {
                memcpy(dst_vals + dst_pos, raw_vals + src_pos, (size_t)copy_len * sizeof(int32_t));
            }
            if (has_eos) {
                dst_vals[dst_pos + copy_len] = eos_id;
            }
            dst_pos += len;
        }
    }
}

void bfd_plan_free(PackPlan* plan) {
    if (!plan) return;
    for (int64_t c = 0; c < plan->n_chunks; c++) {
        free(plan->chunks[c].frag_src_start);
        free(plan->chunks[c].frag_len);
        free(plan->chunks[c].frag_has_eos);
        free(plan->chunks[c].order_frags);
        free(plan->chunks[c].bin_frag_counts);
        free(plan->chunks[c].bin_tok_lens);
    }
    free(plan->chunks);
    free(plan->chunk_bin_offs);
    free(plan->chunk_frag_offs);
    free(plan->chunk_tok_offs);
    free(plan);
}
"""

_c_lib_lock = threading.Lock()
_c_lib: ctypes.CDLL | None = None
_c_lib_attempted = False

# Process-local cache of verified gigatoken Tokenizers keyed by weakref/identity so multi-split calls avoid rebuilding.
_gt_cache: dict[tuple[int, str], tuple[weakref.ref[Any], Any]] = {}


def fast_text_tokenize_enabled() -> bool:
    return os.environ.get("HALO_FAST_TEXT_TOKENIZE", "1").strip().lower() not in ("0", "false", "no", "off")


def fast_pack_enabled() -> bool:
    return os.environ.get("HALO_FAST_PACK", "1").strip().lower() not in ("0", "false", "no", "off")


def fast_parquet_load_enabled() -> bool:
    return os.environ.get("HALO_FAST_PARQUET_LOAD", "1").strip().lower() not in ("0", "false", "no", "off")


def _load_c_lib() -> ctypes.CDLL | None:
    global _c_lib, _c_lib_attempted
    if _c_lib_attempted:
        return _c_lib
    with _c_lib_lock:
        if _c_lib_attempted:
            return _c_lib
        _c_lib_attempted = True
        compiler = shutil.which("gcc") or shutil.which("cc")
        if compiler is None:
            return None
        digest = hashlib.sha256(_C_SOURCE.encode()).hexdigest()[:16]
        cache_dir = Path(tempfile.gettempdir()) / "halo_fast_prep"
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"libhalo_fast_prep_{digest}.so"
        if not so_path.exists():
            src_path = cache_dir / f"halo_fast_prep_{digest}_{os.getpid()}.c"
            tmp_so = cache_dir / f"libhalo_fast_prep_{digest}_{os.getpid()}.so"
            try:
                src_path.write_text(_C_SOURCE)
                subprocess.run(
                    [compiler, "-O3", "-fopenmp", "-shared", "-fPIC", str(src_path), "-o", str(tmp_so)],
                    check=True,
                    capture_output=True,
                )
                os.replace(tmp_so, so_path)
            except Exception as exc:
                logger.debug("Fast C prep helper compilation unavailable (%s); using NumPy fallback.", exc)
                return None
            finally:
                src_path.unlink(missing_ok=True)
                tmp_so.unlink(missing_ok=True)
        try:
            lib = ctypes.CDLL(str(so_path))
            lib.append_eos_trunc_i32.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
            ]
            lib.append_eos_trunc_i32.restype = ctypes.c_int64

            lib.append_eos_no_trunc_i32.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
            ]
            lib.append_eos_no_trunc_i32.restype = None

            lib.bfd_plan_create_ex.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
            lib.bfd_plan_create_ex.restype = ctypes.c_void_p

            lib.bfd_plan_gather_u32_with_eos_i32.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_int,
            ]
            lib.bfd_plan_gather_u32_with_eos_i32.restype = None

            lib.bfd_plan_create.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
            lib.bfd_plan_create.restype = ctypes.c_void_p

            lib.bfd_plan_materialize_meta.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
            ]
            lib.bfd_plan_materialize_meta.restype = None

            lib.bfd_plan_gather_column.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int,
            ]
            lib.bfd_plan_gather_column.restype = None

            lib.bfd_plan_free.argtypes = [ctypes.c_void_p]
            lib.bfd_plan_free.restype = None

            lib.concat_string_chunks.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
            ]
            lib.concat_string_chunks.restype = None
            _c_lib = lib
        except Exception as exc:
            logger.debug("Failed to load fast C prep library (%s); using fallback.", exc)
            _c_lib = None
        return _c_lib


# Eagerly compile/load at import so the compilation does not sit on the hot path if gcc is available.
_load_c_lib()


_PARQUET_COLUMNS_HINT: ContextVar[tuple[str, ...] | None] = ContextVar("_PARQUET_COLUMNS_HINT", default=None)


@contextlib.contextmanager
def parquet_columns_hint(columns: Sequence[str] | None):
    """Hint required column names to :func:`fast_load_local_parquet` without changing loader signatures."""
    val = tuple(dict.fromkeys(c for c in columns if c)) if columns else None
    token = _PARQUET_COLUMNS_HINT.set(val)
    try:
        yield
    finally:
        _PARQUET_COLUMNS_HINT.reset(token)


def fast_load_local_parquet(path: str, columns: Sequence[str] | None = None) -> DatasetDict | None:
    """Read a single local ``.parquet`` file directly into an Arrow ``InMemoryTable`` DatasetDict using parallel
    row-group reads over memory-mapped I/O, optional column pruning, and an explicit metadata fingerprint."""
    if not fast_parquet_load_enabled() or not os.path.isfile(path):
        return None
    pf = pq.ParquetFile(path, memory_map=True)
    effective_cols = columns if columns is not None else _PARQUET_COLUMNS_HINT.get()
    read_cols: list[str] | None = None
    if effective_cols:
        avail = set(pf.schema_arrow.names)
        req = list(dict.fromkeys(c for c in effective_cols if c))
        # Preserve any image columns present in the schema so _reject_unconsumed_image_columns still fires.
        unconsumed_img = avail.intersection(VLM_IMAGE_COLUMNS) - set(req)
        if req and all(c in avail for c in req) and not unconsumed_img:
            read_cols = req
    # Use PyArrow C++ parallel reader without memory_map to avoid multi-thread mmap/FUSE page-fault contention.
    table = pq.read_table(path, columns=read_cols, use_threads=True, memory_map=False)
    st = os.stat(path)
    col_tag = ",".join(read_cols) if read_cols is not None else "*"
    fp = hashlib.md5(f"{os.path.realpath(path)}:{st.st_size}:{st.st_mtime_ns}:{col_tag}".encode()).hexdigest()[:16]
    ds = Dataset(InMemoryTable(table), fingerprint=fp)
    return DatasetDict({"train": ds})


_snapshot_cache_lock = threading.Lock()
_SNAPSHOT_CACHE: dict[tuple[str, int, int, int, int], dict[str, Any]] = {}
_MAX_SNAPSHOT_CACHE = 8
_verified_static_probes: dict[tuple[int, int], bool] = {}


def _snapshot_cache_key(model_path: str) -> tuple[str, int, int, int, int] | None:
    if not (isinstance(model_path, str) and os.path.isdir(model_path)):
        return None
    tok_json = os.path.join(model_path, "tokenizer.json")
    tok_sp = os.path.join(model_path, "tokenizer.model")
    tok_file = tok_json if os.path.isfile(tok_json) else (tok_sp if os.path.isfile(tok_sp) else None)
    if tok_file is None:
        return None
    try:
        st_tok = os.stat(tok_file)
        cfg_file = os.path.join(model_path, "tokenizer_config.json")
        if os.path.isfile(cfg_file):
            st_cfg = os.stat(cfg_file)
            cfg_mtime, cfg_size = st_cfg.st_mtime_ns, st_cfg.st_size
        else:
            cfg_mtime, cfg_size = 0, 0
        return (os.path.realpath(model_path), st_tok.st_mtime_ns, st_tok.st_size, cfg_mtime, cfg_size)
    except OSError:
        return None


def _snapshot_cache_get(key: tuple[str, int, int, int, int] | None) -> dict[str, Any] | None:
    if key is None:
        return None
    with _snapshot_cache_lock:
        entry = _SNAPSHOT_CACHE.get(key)
        return dict(entry) if entry is not None else None


def _snapshot_cache_put(key: tuple[str, int, int, int, int] | None, **fields: Any) -> None:
    if key is None:
        return
    with _snapshot_cache_lock:
        entry = _SNAPSHOT_CACHE.get(key)
        if entry is None:
            if len(_SNAPSHOT_CACHE) >= _MAX_SNAPSHOT_CACHE:
                _SNAPSHOT_CACHE.pop(next(iter(_SNAPSHOT_CACHE)))
            entry = {}
            _SNAPSHOT_CACHE[key] = entry
        for k, v in fields.items():
            if v is not None:
                entry[k] = v


def register_gigatoken_for_tokenizer(tokenizer: Any, gt: Any) -> None:
    """Attach a pre-built ``gigatoken.Tokenizer`` to ``tokenizer`` in the process-local weakref cache."""
    if gt is None:
        return
    is_proxy = type(tokenizer) is GigatokenTokenizerProxy
    base_tok = object.__getattribute__(tokenizer, "_wrapped") if is_proxy else tokenizer
    model_path = str(getattr(base_tok, "name_or_path", ""))
    key = (id(base_tok), model_path)
    with contextlib.suppress(TypeError):
        _gt_cache[key] = (weakref.ref(base_tok), gt)
    snap_key = _snapshot_cache_key(model_path)
    if snap_key is not None:
        rs_tok = getattr(base_tok, "backend_tokenizer", None)
        if rs_tok is None and type(base_tok) is _FastTextTokenizerProxy:
            rs_tok = getattr(base_tok, "_rs", None)
        proxy = base_tok if type(base_tok) is _FastTextTokenizerProxy else None
        if proxy is None and rs_tok is not None and _hf_tokenizers is not None and isinstance(rs_tok, _hf_tokenizers.Tokenizer):
            proxy = _try_build_fast_text_tokenizer_proxy(model_path, rs_tok, gt)
        _snapshot_cache_put(snap_key, gt=gt, rs=rs_tok, proxy=proxy)


def try_build_gigatoken_from_path(model_path: str) -> Any:
    """Build or fetch a cached ``gigatoken.Tokenizer`` for an immutable local snapshot directory."""
    if gigatoken is None or ak is None or not fast_text_tokenize_enabled():
        return None
    snap_key = _snapshot_cache_key(model_path)
    if snap_key is None:
        return None
    cached = _snapshot_cache_get(snap_key)
    if cached is not None and cached.get("gt") is not None:
        return cached["gt"]
    try:
        gt = gigatoken.Tokenizer(model_path)
    except Exception:
        return None
    _snapshot_cache_put(snap_key, gt=gt)
    return gt


def prewarm_gigatoken_for_tokenizer(tokenizer: Any) -> None:
    """Build and cache the ``gigatoken.Tokenizer`` for ``tokenizer`` (parity verification still runs on encode)."""
    if gigatoken is None or ak is None or not fast_text_tokenize_enabled():
        return
    is_proxy = type(tokenizer) is GigatokenTokenizerProxy
    base_tok = object.__getattribute__(tokenizer, "_wrapped") if is_proxy else tokenizer
    key = (id(base_tok), str(getattr(base_tok, "name_or_path", "")))
    cached = _gt_cache.get(key)
    if cached is not None and cached[0]() is base_tok:
        return
    try:
        gt = gigatoken.Tokenizer(base_tok)
    except Exception:
        return
    register_gigatoken_for_tokenizer(base_tok, gt)


def _arrow_string_to_awkward_zero_copy(col: pa.Array):
    assert ak is not None
    if col.null_count != 0:
        raise ValueError("Expected non-null string column")
    off_buf, val_buf = col.buffers()[1], col.buffers()[2]
    n = len(col)
    if pa.types.is_large_string(col.type):
        offsets64 = np.frombuffer(off_buf, dtype=np.int64, offset=col.offset * 8, count=n + 1)
    else:
        offsets32 = np.frombuffer(off_buf, dtype=np.int32, offset=col.offset * 4, count=n + 1)
        offsets64 = offsets32.astype(np.int64, copy=False)
    data_u8 = np.frombuffer(val_buf, dtype=np.uint8) if val_buf is not None else np.empty(0, dtype=np.uint8)
    return ak.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(offsets64),
            ak.contents.NumpyArray(data_u8, parameters={"__array__": "char"}),
            parameters={"__array__": "string"},
        )
    )


def _verify_gigatoken_parity(gt: Any, tokenizer: Any, sample_texts: list[str]) -> bool:
    """Verify bit-exact parity of ``gt`` against ``tokenizer`` on standard probes, special tokens, and live sample."""
    is_proxy = type(tokenizer) is GigatokenTokenizerProxy
    base_tok = object.__getattribute__(tokenizer, "_wrapped") if is_proxy else tokenizer
    pair_key = (id(gt), id(base_tok))
    probes: list[str] = []
    if not _verified_static_probes.get(pair_key):
        probes.extend(_PROBE_TEXTS)
        specials = [tok for tok in getattr(base_tok, "all_special_tokens", ()) if isinstance(tok, str)]
        if specials:
            probes.append(" text between ".join(specials[:8]))
    probes.extend(sample_texts[:16])
    if not probes:
        return True
    try:
        expected = base_tok(probes, add_special_tokens=False, truncation=False)["input_ids"]
        actual = gt.encode_batch(probes, parallel=False).to_list()
        if len(actual) != len(expected):
            return False
        for a, b in zip(actual, expected, strict=True):
            if a != b:
                logger.debug("gigatoken parity mismatch on probe; falling back to HF path.")
                return False
    except Exception as exc:
        logger.debug("gigatoken parity probe raised %s; falling back to HF path.", exc)
        return False
    if len(_verified_static_probes) > 32:
        _verified_static_probes.clear()
    _verified_static_probes[pair_key] = True
    return True


def _resolve_verified_gigatoken(tokenizer: Any, sample_texts: list[str]):
    """Build or fetch a ``gigatoken.Tokenizer`` and verify bit-exact parity with ``tokenizer`` on probes + sample."""
    if gigatoken is None or ak is None:
        return None

    is_proxy = type(tokenizer) is GigatokenTokenizerProxy
    base_tok = object.__getattribute__(tokenizer, "_wrapped") if is_proxy else tokenizer
    key = (id(base_tok), str(getattr(base_tok, "name_or_path", "")))
    cached = _gt_cache.get(key)
    if cached is not None and cached[0]() is base_tok:
        gt = cached[1]
    else:
        try:
            gt = gigatoken.Tokenizer(base_tok)
        except Exception as exc:
            logger.debug("gigatoken.Tokenizer unavailable for %s: %s", getattr(base_tok, "name_or_path", "?"), exc)
            return None
        register_gigatoken_for_tokenizer(base_tok, gt)

    if not _verify_gigatoken_parity(gt, base_tok, sample_texts):
        return None
    return gt


def _finalize_ak_tokenized(
    ak_ids: Any,
    tokenizer: Any,
    *,
    original_len: int,
    valid_count: int,
    source_tag: str,
    text_field: str,
    max_length: int,
    append_eos: bool,
    truncate: bool,
    include_attention_mask: bool,
    split_name: str,
    num_threads: int,
) -> Dataset | None:
    raw_offs = np.asarray(ak_ids.layout.offsets.data, dtype=np.int64)
    raw_vals = np.asarray(ak_ids.layout.content.data, dtype=np.uint32)

    eos_id = getattr(tokenizer, "eos_token_id", None)
    add_eos = bool(append_eos and eos_id is not None)
    cap = (max_length - 1 if add_eos else max_length) if truncate else -1
    if truncate and cap < 0:
        cap = 0

    n_rows = len(raw_offs) - 1
    c_lib = _load_c_lib()
    offs_i32_ready: np.ndarray | None = None
    out_offs: np.ndarray | None = None
    if c_lib is not None and not truncate:
        total_out = int(raw_offs[-1]) + (n_rows if add_eos else 0)
        if total_out < (1 << 31):
            offs_i32_ready = np.empty(n_rows + 1, dtype=np.int32)
            out_vals = np.empty(total_out, dtype=np.int32)
            c_lib.append_eos_no_trunc_i32(
                raw_vals.ctypes.data,
                raw_offs.ctypes.data,
                n_rows,
                int(eos_id or 0),
                1 if add_eos else 0,
                out_vals.ctypes.data,
                offs_i32_ready.ctypes.data,
                max(1, num_threads),
            )
        else:
            out_offs = np.empty(n_rows + 1, dtype=np.int64)
            out_vals = np.empty(total_out, dtype=np.int32)
            c_lib.append_eos_trunc_i32(
                raw_vals.ctypes.data,
                raw_offs.ctypes.data,
                n_rows,
                int(eos_id or 0),
                1 if add_eos else 0,
                -1,
                out_vals.ctypes.data,
                out_offs.ctypes.data,
                max(1, num_threads),
            )
    elif c_lib is not None:
        out_offs = np.empty(n_rows + 1, dtype=np.int64)
        total_out = int(
            c_lib.append_eos_trunc_i32(
                raw_vals.ctypes.data,
                raw_offs.ctypes.data,
                n_rows,
                int(eos_id or 0),
                1 if add_eos else 0,
                int(cap),
                0,
                out_offs.ctypes.data,
                max(1, num_threads),
            )
        )
        out_vals = np.empty(total_out, dtype=np.int32)
        c_lib.append_eos_trunc_i32(
            raw_vals.ctypes.data,
            raw_offs.ctypes.data,
            n_rows,
            int(eos_id or 0),
            1 if add_eos else 0,
            int(cap),
            out_vals.ctypes.data,
            out_offs.ctypes.data,
            max(1, num_threads),
        )
    elif not truncate and not add_eos:
        out_offs = raw_offs
        total_out = int(out_offs[-1])
        out_vals = raw_vals.astype(np.int32, copy=False)
    elif not truncate and add_eos:
        out_offs = raw_offs + np.arange(n_rows + 1, dtype=np.int64)
        total_out = int(out_offs[-1])
        out_vals = np.empty(total_out, dtype=np.int32)
        eos_pos = out_offs[1:] - 1
        mask = np.ones(total_out, dtype=np.bool_)
        mask[eos_pos] = False
        out_vals[mask] = raw_vals.astype(np.int32, copy=False)
        out_vals[eos_pos] = int(eos_id)
    else:
        return None

    if offs_i32_ready is not None:
        offs_pa = pa.array(offs_i32_ready, type=pa.int32())
        ids_pa = pa.ListArray.from_arrays(offs_pa, pa.array(out_vals, type=pa.int32()))
    elif total_out < (1 << 31):
        assert out_offs is not None
        offs_pa = pa.array(out_offs.astype(np.int32, copy=False), type=pa.int32())
        ids_pa = pa.ListArray.from_arrays(offs_pa, pa.array(out_vals, type=pa.int32()))
    else:
        assert out_offs is not None
        offs_pa = pa.array(out_offs, type=pa.int64())
        ids_pa = pa.LargeListArray.from_arrays(offs_pa, pa.array(out_vals, type=pa.int32()))

    cols: dict[str, pa.Array] = {"input_ids": ids_pa}
    if include_attention_mask:
        ones = np.ones(total_out, dtype=np.int8)
        if total_out < (1 << 31):
            cols["attention_mask"] = pa.ListArray.from_arrays(offs_pa, pa.array(ones, type=pa.int8()))
        else:
            cols["attention_mask"] = pa.LargeListArray.from_arrays(offs_pa, pa.array(ones, type=pa.int8()))

    report_rejected_rows(original_len, valid_count, f"text tokenization of '{split_name}'")
    fp = hashlib.md5(
        f"fast_tok:{source_tag}:{getattr(tokenizer, 'name_or_path', '')}:{text_field}:{max_length}:{append_eos}:{truncate}:{include_attention_mask}:{valid_count}:{total_out}".encode()
    ).hexdigest()[:16]
    return Dataset(InMemoryTable(pa.table(cols)), fingerprint=fp)


def fast_tokenize_text_arrow(
    dataset: Dataset,
    tokenizer: Any,
    *,
    text_field: str,
    max_length: int,
    append_eos: bool,
    truncate: bool,
    include_attention_mask: bool,
    split_name: str,
    num_threads: int,
) -> Dataset | None:
    """Zero-copy Arrow -> gigatoken Rust -> Arrow text-mode tokenization. Returns ``None`` to fall back."""
    if not fast_text_tokenize_enabled() or len(dataset) < _MIN_FAST_TEXT_ROWS:
        return None
    if text_field not in dataset.column_names:
        return None
    try:
        arrow_col = dataset.data.column(text_field)
    except Exception:
        return None
    if not (pa.types.is_string(arrow_col.type) or pa.types.is_large_string(arrow_col.type)):
        return None

    original_len = len(dataset)
    # Fast byte-length emptiness check (no UTF-8 codepoint scan!) + parallel OpenMP chunk concat when multi-chunk.
    chunks = arrow_col.chunks
    filtered_chunks: list[pa.Array] = []
    valid_count = 0
    for ch in chunks:
        if len(ch) == 0:
            continue
        has_null = ch.null_count > 0
        # Check empty strings via raw offset deltas (0.2ms for 100k rows vs ~150ms for pc.utf8_length!).
        off_buf = ch.buffers()[1]
        is_large = pa.types.is_large_string(ch.type)
        offs = (
            np.frombuffer(off_buf, dtype=np.int64, offset=ch.offset * 8, count=len(ch) + 1)
            if is_large
            else np.frombuffer(off_buf, dtype=np.int32, offset=ch.offset * 4, count=len(ch) + 1)
        )
        all_non_empty = bool(np.all(offs[1:] > offs[:-1]))
        if not has_null and all_non_empty:
            filtered_chunks.append(ch)
            valid_count += len(ch)
        else:
            mask = pc.and_(pc.is_valid(ch), pc.greater(pc.binary_length(ch), 0))
            kept = pc.filter(ch, mask)
            if len(kept) > 0:
                filtered_chunks.append(kept)
                valid_count += len(kept)

    if valid_count == 0:
        return None

    sample_texts: list[str] = []
    for ch in filtered_chunks:
        need = 16 - len(sample_texts)
        if need <= 0:
            break
        sample_texts.extend(ch.slice(0, min(need, len(ch))).to_pylist())

    gt = _resolve_verified_gigatoken(tokenizer, sample_texts)
    if gt is None:
        return None

    c_lib = _load_c_lib()
    if len(filtered_chunks) == 1:
        ak_texts = _arrow_string_to_awkward_zero_copy(filtered_chunks[0])
    elif c_lib is not None:
        # Parallel OpenMP concatenation of multi-chunk string buffers directly into one Awkward string array.
        n_ch = len(filtered_chunks)
        src_data_ptrs = np.empty(n_ch, dtype=np.uint64)
        src_off_ptrs = np.empty(n_ch, dtype=np.uint64)
        ch_rows = np.empty(n_ch, dtype=np.int64)
        ch_row_offs = np.empty(n_ch, dtype=np.int64)
        ch_byte_offs = np.empty(n_ch, dtype=np.int64)
        ch_base_bytes = np.empty(n_ch, dtype=np.int64)
        ch_is_large = np.empty(n_ch, dtype=np.int32)
        keep_alive: list[Any] = []
        row_acc = 0
        byte_acc = 0
        for idx, ch in enumerate(filtered_chunks):
            is_large = pa.types.is_large_string(ch.type)
            off_buf, val_buf = ch.buffers()[1], ch.buffers()[2]
            nr = len(ch)
            offs_np = (
                np.frombuffer(off_buf, dtype=np.int64, offset=ch.offset * 8, count=nr + 1)
                if is_large
                else np.frombuffer(off_buf, dtype=np.int32, offset=ch.offset * 4, count=nr + 1)
            )
            data_np = np.frombuffer(val_buf, dtype=np.uint8) if val_buf is not None else np.empty(0, dtype=np.uint8)
            keep_alive.append((offs_np, data_np))
            b_start = int(offs_np[0])
            b_len = int(offs_np[nr]) - b_start
            src_data_ptrs[idx] = data_np.ctypes.data
            src_off_ptrs[idx] = offs_np.ctypes.data
            ch_rows[idx] = nr
            ch_row_offs[idx] = row_acc
            ch_byte_offs[idx] = byte_acc
            ch_base_bytes[idx] = b_start
            ch_is_large[idx] = 1 if is_large else 0
            row_acc += nr
            byte_acc += b_len
        out_str_offs = np.empty(row_acc + 1, dtype=np.int64)
        out_str_data = np.empty(byte_acc, dtype=np.uint8)
        c_lib.concat_string_chunks(
            src_data_ptrs.ctypes.data,
            src_off_ptrs.ctypes.data,
            ch_rows.ctypes.data,
            ch_row_offs.ctypes.data,
            ch_byte_offs.ctypes.data,
            ch_base_bytes.ctypes.data,
            ch_is_large.ctypes.data,
            n_ch,
            out_str_offs.ctypes.data,
            out_str_data.ctypes.data,
            max(1, num_threads),
        )
        assert ak is not None
        ak_texts = ak.Array(
            ak.contents.ListOffsetArray(
                ak.index.Index64(out_str_offs),
                ak.contents.NumpyArray(out_str_data, parameters={"__array__": "char"}),
                parameters={"__array__": "string"},
            )
        )
    else:
        combined = pa.concat_arrays(filtered_chunks)
        ak_texts = _arrow_string_to_awkward_zero_copy(combined)
    ak_ids = gt.encode_batch(ak_texts, parallel=num_threads > 1)
    return _finalize_ak_tokenized(
        ak_ids,
        tokenizer,
        original_len=original_len,
        valid_count=valid_count,
        source_tag=str(getattr(dataset, "_fingerprint", "")),
        text_field=text_field,
        max_length=max_length,
        append_eos=append_eos,
        truncate=truncate,
        include_attention_mask=include_attention_mask,
        split_name=split_name,
        num_threads=num_threads,
    )


class _FastTextTokenizerProxy:
    """Lightweight Rust-backed tokenizer proxy for raw-text Parquet streaming.

    Provides the exact metadata and special-token interface consumed by ``preprocess_dataset``
    and ``_finalize_ak_tokenized`` without incurring Python ``AutoTokenizer.from_pretrained``
    startup overhead or GIL contention against Rust ``gigatoken`` worker threads.
    """

    def __init__(
        self,
        *,
        model_path: str,
        backend_tokenizer: Any,
        vocab_size: int,
        eos_token: str,
        eos_token_id: int,
        bos_token: str | None,
        bos_token_id: int | None,
        pad_token: str,
        pad_token_id: int | None,
    ) -> None:
        self.name_or_path = model_path
        self.backend_tokenizer = backend_tokenizer
        self._vocab_size = int(vocab_size)
        self.eos_token = eos_token
        self.eos_token_id = int(eos_token_id)
        self.bos_token = bos_token
        self.bos_token_id = None if bos_token_id is None else int(bos_token_id)
        self.pad_token = pad_token
        self.pad_token_id = None if pad_token_id is None else int(pad_token_id)
        self.chat_template = None
        self.is_fast = True

    def __len__(self) -> int:
        return self._vocab_size


def _extract_token_str(val: Any) -> str | None:
    if isinstance(val, str) and val:
        return val
    if isinstance(val, dict):
        content = val.get("content")
        if isinstance(content, str) and content:
            return content
    return None


def _try_build_fast_text_tokenizer_proxy(model_path: str, rs_tok: Any, gt: Any) -> _FastTextTokenizerProxy | None:
    """Construct a verified ``_FastTextTokenizerProxy`` from ``tokenizer_config.json`` + Rust ``tokenizers``."""
    try:
        cfg_path = os.path.join(model_path, "tokenizer_config.json")
        stm_path = os.path.join(model_path, "special_tokens_map.json")
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8")) if os.path.isfile(cfg_path) else {}
        stm = json.loads(Path(stm_path).read_text(encoding="utf-8")) if os.path.isfile(stm_path) else {}
        if not isinstance(cfg, dict):
            return None
        if cfg.get("add_bos_token") is True or cfg.get("add_eos_token") is True:
            return None
        eos_token = _extract_token_str(cfg.get("eos_token")) or _extract_token_str(stm.get("eos_token"))
        if eos_token is None:
            return None
        eos_id = rs_tok.token_to_id(eos_token)
        if eos_id is None:
            return None
        bos_token = _extract_token_str(cfg.get("bos_token")) or _extract_token_str(stm.get("bos_token"))
        bos_id = rs_tok.token_to_id(bos_token) if bos_token is not None else None
        pad_token = _extract_token_str(cfg.get("pad_token")) or _extract_token_str(stm.get("pad_token")) or eos_token
        pad_id = rs_tok.token_to_id(pad_token) if pad_token is not None else eos_id
        rs_vocab = int(rs_tok.get_vocab_size(with_added_tokens=True))
        gt_vocab = int(getattr(gt, "vocab_size", -1))
        if rs_vocab <= 0 or rs_vocab != gt_vocab:
            return None
        return _FastTextTokenizerProxy(
            model_path=model_path,
            backend_tokenizer=rs_tok,
            vocab_size=rs_vocab,
            eos_token=eos_token,
            eos_token_id=int(eos_id),
            bos_token=bos_token,
            bos_token_id=bos_id,
            pad_token=pad_token,
            pad_token_id=pad_id,
        )
    except Exception:
        return None


def fast_pack_ak_tokenized_bfd(
    ak_ids: Any,
    tokenizer: Any,
    *,
    original_len: int,
    valid_count: int,
    source_tag: str,
    text_field: str,
    seq_length: int,
    strategy: str,
    append_eos: bool,
    batch_rows: int = 1000,
    split_name: str = "train",
    num_threads: int = 16,
) -> Dataset | None:
    """Fused C/OpenMP EOS injection + exact BFD packing directly from gigatoken's uint32 Awkward buffer."""
    if not fast_pack_enabled() or strategy not in ("bfd", "bfd_split"):
        return None
    c_lib = _load_c_lib()
    if c_lib is None:
        return None

    raw_offs = np.ascontiguousarray(ak_ids.layout.offsets.data, dtype=np.int64)
    raw_vals = np.ascontiguousarray(ak_ids.layout.content.data, dtype=np.uint32)
    n_rows = len(raw_offs) - 1
    if n_rows <= 0:
        return None

    eos_id = getattr(tokenizer, "eos_token_id", None)
    add_eos = 1 if (append_eos and eos_id is not None) else 0
    split_mode = 1 if strategy == "bfd_split" else 0
    meta = np.zeros(3, dtype=np.int64)
    plan = c_lib.bfd_plan_create_ex(
        raw_offs.ctypes.data,
        n_rows,
        int(batch_rows),
        int(seq_length),
        split_mode,
        add_eos,
        max(1, num_threads),
        meta.ctypes.data,
    )
    if not plan:
        return None

    try:
        total_bins, total_frags, total_tokens = int(meta[0]), int(meta[1]), int(meta[2])
        out_tok_offs = np.empty(total_bins + 1, dtype=np.int64)
        out_seqlen_offs = np.empty(total_bins + 1, dtype=np.int32)
        out_seqlen_vals = np.empty(total_frags, dtype=np.int32)
        c_lib.bfd_plan_materialize_meta(
            plan,
            out_tok_offs.ctypes.data,
            out_seqlen_offs.ctypes.data,
            out_seqlen_vals.ctypes.data,
            max(1, num_threads),
        )
        dst_vals = np.empty(total_tokens, dtype=np.int32)
        if total_tokens > 0:
            c_lib.bfd_plan_gather_u32_with_eos_i32(
                plan,
                raw_vals.ctypes.data,
                int(eos_id or 0),
                dst_vals.ctypes.data,
                max(1, num_threads),
            )
        if total_tokens < (1 << 31):
            ids_pa = pa.ListArray.from_arrays(
                pa.array(out_tok_offs.astype(np.int32, copy=False), type=pa.int32()),
                pa.array(dst_vals, type=pa.int32()),
            )
        else:
            ids_pa = pa.LargeListArray.from_arrays(
                pa.array(out_tok_offs, type=pa.int64()),
                pa.array(dst_vals, type=pa.int32()),
            )
        seq_lengths_pa = pa.ListArray.from_arrays(
            pa.array(out_seqlen_offs, type=pa.int32()),
            pa.array(out_seqlen_vals, type=pa.int32()),
        )
        report_rejected_rows(original_len, valid_count, f"text tokenization of '{split_name}'")
        out_table = pa.table({"input_ids": ids_pa, "seq_lengths": seq_lengths_pa})
        fp = hashlib.md5(
            f"fast_stream_pack:{source_tag}:{getattr(tokenizer, 'name_or_path', '')}:{text_field}:{seq_length}:{strategy}:{append_eos}:{total_bins}:{total_tokens}".encode()
        ).hexdigest()[:16]
        return Dataset(InMemoryTable(out_table), fingerprint=fp)
    finally:
        c_lib.bfd_plan_free(plan)


def fast_stream_parquet_text_and_tokenizer(
    parquet_path: str,
    model_path: str,
    load_tokenizer_fn: Any,
    *,
    declared_cols: Sequence[str] | None,
    text_field: str,
    max_length: int,
    append_eos: bool,
    truncate: bool,
    include_attention_mask: bool,
    num_threads: int,
    has_tokenizer_overrides: bool = False,
    pack_strategy: str | None = None,
) -> tuple[Any, Dataset] | tuple[Any, Dataset, bool] | None:
    """Stream-tokenize a local raw-text ``.parquet`` directly in Rust via ``gigatoken.ParquetFileSource`` concurrently
    with HuggingFace Rust ``tokenizers.Tokenizer`` (falling back cleanly to ``load_tokenizer_fn()`` whenever
    overrides, special-token insertion flags, or parity checks require it). Eliminates both intermediate Arrow string
    materialization and Python GIL starvation while preserving bit-exact token IDs and metadata."""
    if (
        gigatoken is None
        or ak is None
        or not fast_text_tokenize_enabled()
        or not fast_parquet_load_enabled()
        or not os.path.isfile(parquet_path)
        or not parquet_path.endswith(".parquet")
        or not (isinstance(model_path, str) and os.path.isdir(model_path))
    ):
        return None
    tok_json_path = os.path.join(model_path, "tokenizer.json")
    has_tok_json = os.path.isfile(tok_json_path)
    if not (has_tok_json or os.path.isfile(os.path.join(model_path, "tokenizer.model"))):
        return None

    try:
        pf = pq.ParquetFile(parquet_path)
        schema = pf.schema_arrow
        avail = set(schema.names)
        if text_field not in avail:
            return None
        if declared_cols and not all(c in avail for c in declared_cols):
            return None
        req_set = set(declared_cols or (text_field,))
        if avail.intersection(VLM_IMAGE_COLUMNS) - req_set:
            return None
        text_type = schema.field(text_field).type
        if not (pa.types.is_string(text_type) or pa.types.is_large_string(text_type)):
            return None
        num_rows = pf.metadata.num_rows
        if num_rows < _MIN_FAST_TEXT_ROWS:
            return None
    except Exception:
        return None

    use_rust_proxy = (not has_tokenizer_overrides) and has_tok_json and (_hf_tokenizers is not None)

    def _sample_head_texts() -> list[tuple[int, str]]:
        # Read only a single tiny batch from the first Parquet page instead of decoding the entire row group.
        batch = next(pf.iter_batches(batch_size=64, columns=[text_field], use_threads=False), None)
        if batch is None:
            return []
        out: list[tuple[int, str]] = []
        for idx, s in enumerate(batch.column(0).to_pylist()):
            if isinstance(s, str) and s:
                out.append((idx, s))
                if len(out) >= 16:
                    break
        return out

    snap_key = _snapshot_cache_key(model_path)
    cached_snap = _snapshot_cache_get(snap_key)
    cached_gt = cached_snap.get("gt") if cached_snap is not None else None
    cached_rs = cached_snap.get("rs") if (cached_snap is not None and use_rust_proxy) else None
    cached_proxy = cached_snap.get("proxy") if (cached_snap is not None and use_rust_proxy) else None

    def _rust_stream():
        gt_local = cached_gt if cached_gt is not None else gigatoken.Tokenizer(model_path)
        ak_ids_local = gt_local.encode_files(gigatoken.ParquetFileSource([parquet_path], text_field), parallel=num_threads > 1)
        return gt_local, ak_ids_local

    def _rust_verify_side():
        samples = _sample_head_texts()
        if not samples:
            return None, samples, None
        rs_local = cached_rs if cached_rs is not None else _hf_tokenizers.Tokenizer.from_file(tok_json_path)
        expected = [rs_local.encode(t, add_special_tokens=True).ids for _, t in samples]
        return rs_local, samples, expected

    tokenizer: Any = None
    try:
        if use_rust_proxy:
            if cached_gt is not None and cached_rs is not None:
                rs_tok, sample_pairs, expected_ids = _rust_verify_side()
                gt, ak_ids = _rust_stream()
            else:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    rust_fut = pool.submit(_rust_stream)
                    verify_fut = pool.submit(_rust_verify_side)
                    rs_tok, sample_pairs, expected_ids = verify_fut.result()
                    gt, ak_ids = rust_fut.result()
        else:
            sample_pairs = _sample_head_texts()
            gt, ak_ids = _rust_stream()
            rs_tok, expected_ids = None, None
    except Exception as exc:
        logger.debug("Direct ParquetFileSource streaming unavailable (%s); falling back.", exc)
        return None

    if not sample_pairs:
        return None

    raw_offs = np.asarray(ak_ids.layout.offsets.data, dtype=np.int64)
    if len(raw_offs) - 1 != num_rows:
        return None
    # If any null/empty document produced 0 tokens, fall back so exact empty-row rejection semantics run unchanged.
    if not bool(np.all(raw_offs[1:] > raw_offs[:-1])):
        return None
    raw_vals = np.asarray(ak_ids.layout.content.data)

    if rs_tok is not None and expected_ids is not None:
        proxy = cached_proxy if cached_proxy is not None else _try_build_fast_text_tokenizer_proxy(model_path, rs_tok, gt)
        if proxy is not None:
            parity_ok = True
            for (row_idx, _text), exp in zip(sample_pairs, expected_ids, strict=True):
                s0, s1 = int(raw_offs[row_idx]), int(raw_offs[row_idx + 1])
                if raw_vals[s0:s1].tolist() != exp:
                    parity_ok = False
                    break
            if parity_ok:
                tokenizer = proxy
                _snapshot_cache_put(snap_key, gt=gt, rs=rs_tok, proxy=proxy)

    if tokenizer is None:
        # Unstarved fallback: load AutoTokenizer AFTER Rust threads finish to avoid Python GIL/allocator contention.
        tokenizer = load_tokenizer_fn()
        register_gigatoken_for_tokenizer(tokenizer, gt)
        sample_texts = [t for _, t in sample_pairs]
        if not _verify_gigatoken_parity(gt, tokenizer, sample_texts):
            return None
    else:
        register_gigatoken_for_tokenizer(tokenizer, gt)

    st = os.stat(parquet_path)
    src_tag = f"pqstream:{os.path.realpath(parquet_path)}:{st.st_size}:{st.st_mtime_ns}"
    if pack_strategy in ("bfd", "bfd_split") and not truncate and not include_attention_mask:
        packed_ds = fast_pack_ak_tokenized_bfd(
            ak_ids,
            tokenizer,
            original_len=num_rows,
            valid_count=num_rows,
            source_tag=src_tag,
            text_field=text_field,
            seq_length=max_length,
            strategy=pack_strategy,
            append_eos=append_eos,
            split_name="train",
            num_threads=num_threads,
        )
        if packed_ds is not None:
            return tokenizer, packed_ds, True

    ds = _finalize_ak_tokenized(
        ak_ids,
        tokenizer,
        original_len=num_rows,
        valid_count=num_rows,
        source_tag=src_tag,
        text_field=text_field,
        max_length=max_length,
        append_eos=append_eos,
        truncate=truncate,
        include_attention_mask=include_attention_mask,
        split_name="train",
        num_threads=num_threads,
    )
    if ds is None:
        return None
    if pack_strategy is not None:
        return tokenizer, ds, False
    return tokenizer, ds


def fast_bfd_pack_arrow(
    documents: Dataset,
    *,
    seq_length: int,
    strategy: str,
    batch_rows: int,
    num_threads: int,
) -> Dataset | None:
    """OpenMP C exact implementation of TRL's ``_pack_bfd`` across ``batch_rows`` chunks. Returns ``None`` to fall back."""
    if not fast_pack_enabled() or strategy not in ("bfd", "bfd_split"):
        return None
    if len(documents) == 0:
        return None
    c_lib = _load_c_lib()
    if c_lib is None:
        return None

    table = documents.data.table if hasattr(documents.data, "table") else documents.data
    table = table.combine_chunks()
    col_names = list(table.column_names)
    if not col_names:
        return None

    # Validate every column is a non-null list/large_list of fixed-width int32/int64/int16/int8/uint32.
    arrays: list[pa.Array] = []
    elem_specs: list[tuple[pa.DataType, np.dtype, bool]] = []
    for name in col_names:
        arr = table.column(name).chunks[0]
        if arr.null_count != 0:
            return None
        is_large = pa.types.is_large_list(arr.type)
        if not (is_large or pa.types.is_list(arr.type)):
            return None
        val_type = arr.type.value_type
        if arr.values.null_count != 0:
            return None
        if val_type in (pa.int32(), pa.int64(), pa.int16(), pa.int8(), pa.uint32(), pa.uint64()):
            np_dt = np.dtype(val_type.to_pandas_dtype())
        else:
            return None
        arrays.append(arr)
        elem_specs.append((val_type, np_dt, is_large))

    # Extract normalized int64 offsets (base 0) of column 0; each column slices its values from its own offsets[0].
    col0 = arrays[0]
    n_rows = len(col0)
    raw_offs0 = col0.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    in_offs = np.ascontiguousarray(raw_offs0 - raw_offs0[0], dtype=np.int64)

    # Verify all columns have matching per-row lengths (same guard as TRL's _check_if_columns_can_be_packed).
    if len(arrays) > 1:
        len0 = np.diff(in_offs)
        for arr in arrays[1:]:
            if not np.array_equal(np.diff(arr.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)), len0):
                return None

    meta = np.zeros(3, dtype=np.int64)
    split_mode = 1 if strategy == "bfd_split" else 0
    plan = c_lib.bfd_plan_create(
        in_offs.ctypes.data,
        n_rows,
        int(batch_rows),
        int(seq_length),
        split_mode,
        max(1, num_threads),
        meta.ctypes.data,
    )
    if not plan:
        return None

    try:
        total_bins, total_frags, total_tokens = int(meta[0]), int(meta[1]), int(meta[2])
        out_tok_offs = np.empty(total_bins + 1, dtype=np.int64)
        out_seqlen_offs = np.empty(total_bins + 1, dtype=np.int32)
        out_seqlen_vals = np.empty(total_frags, dtype=np.int32)
        c_lib.bfd_plan_materialize_meta(
            plan,
            out_tok_offs.ctypes.data,
            out_seqlen_offs.ctypes.data,
            out_seqlen_vals.ctypes.data,
            max(1, num_threads),
        )

        out_cols: list[pa.Array] = []
        for arr, (val_type, np_dt, is_large) in zip(arrays, elem_specs, strict=True):
            col_offs = arr.offsets.to_numpy(zero_copy_only=False)
            v_start = int(col_offs[0])
            v_end = int(col_offs[-1])
            sliced_vals = arr.values.slice(v_start, v_end - v_start)
            src_vals_np = sliced_vals.to_numpy(zero_copy_only=False)
            if src_vals_np.dtype != np_dt or not src_vals_np.flags.c_contiguous:
                src_vals_np = np.ascontiguousarray(src_vals_np, dtype=np_dt)
            dst_vals_np = np.empty(total_tokens, dtype=np_dt)
            if total_tokens > 0:
                c_lib.bfd_plan_gather_column(
                    plan,
                    src_vals_np.ctypes.data,
                    dst_vals_np.ctypes.data,
                    int(np_dt.itemsize),
                    max(1, num_threads),
                )
            if is_large or total_tokens >= (1 << 31):
                pa_col = pa.LargeListArray.from_arrays(
                    pa.array(out_tok_offs, type=pa.int64()),
                    pa.array(dst_vals_np, type=val_type),
                )
            else:
                pa_col = pa.ListArray.from_arrays(
                    pa.array(out_tok_offs.astype(np.int32, copy=False), type=pa.int32()),
                    pa.array(dst_vals_np, type=val_type),
                )
            out_cols.append(pa_col)

        seq_lengths_pa = pa.ListArray.from_arrays(
            pa.array(out_seqlen_offs, type=pa.int32()),
            pa.array(out_seqlen_vals, type=pa.int32()),
        )
        out_table = pa.Table.from_arrays(out_cols + [seq_lengths_pa], names=col_names + ["seq_lengths"])
        fp = hashlib.md5(
            f"fast_bfd:{getattr(documents, '_fingerprint', '')}:{strategy}:{seq_length}:{batch_rows}:{total_bins}:{total_tokens}".encode()
        ).hexdigest()[:16]
        return Dataset(InMemoryTable(out_table), fingerprint=fp)
    finally:
        c_lib.bfd_plan_free(plan)


def fast_save_disk_enabled() -> bool:
    """Enabled by default; set ``HALO_FAST_SAVE_DISK=0`` to fall back to HF ``save_to_disk``."""
    return os.environ.get("HALO_FAST_SAVE_DISK", "1").strip().lower() not in ("0", "false", "no", "off")


def _table_with_hf_metadata(ds: Dataset, table: pa.Table) -> pa.Table:
    meta = dict(table.schema.metadata or {})
    if b"huggingface" not in meta:
        meta[b"huggingface"] = json.dumps({"info": {"features": ds.features.to_dict()}}).encode("utf-8")
        return table.replace_schema_metadata(meta)
    return table


def _can_fast_save_dataset(ds: Dataset) -> bool:
    return (
        fast_save_disk_enabled()
        and ds._indices is None
        and len(ds) > 0
        and ds._format_type is None
        and not ds._format_kwargs
        and isinstance(ds._data, (InMemoryTable, MemoryMappedTable))
    )


def _write_arrow_ipc_table(table: pa.Table, fpath: str, max_chunksize: int = 4096) -> int:
    with pa.OSFile(fpath, "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table, max_chunksize=max_chunksize)
    return os.path.getsize(fpath)


def _write_hf_dataset_sidecars(ds: Dataset, dest_dir: str, filenames: list[str], fingerprint: str | None = None) -> None:
    state = {
        "_data_files": [{"filename": name} for name in filenames],
        "_fingerprint": fingerprint if fingerprint is not None else ds._fingerprint,
        "_format_columns": ds._format_columns,
        "_format_kwargs": ds._format_kwargs,
        "_format_type": ds._format_type,
        "_output_all_columns": ds._output_all_columns,
        "_split": str(ds._split) if ds._split is not None else None,
    }
    with open(os.path.join(dest_dir, "state.json"), "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)
    info_dict = hf_asdict(ds._info)
    sorted_info = {k: info_dict[k] for k in sorted(info_dict)}
    with open(os.path.join(dest_dir, "dataset_info.json"), "w", encoding="utf-8") as f:
        json.dump(sorted_info, f, indent=2)


def fast_save_dataset_to_disk(ds: Dataset, dest_dir: str, *, num_files: int | None = None) -> bool:
    """Write a single HF ``Dataset`` directory using parallel zero-copy PyArrow IPC streams.

    Returns ``True`` if written via the fast path, ``False`` if caller should use ``ds.save_to_disk(dest_dir)``.
    """
    if not _can_fast_save_dataset(ds):
        return False
    os.makedirs(dest_dir, exist_ok=True)
    raw_tbl = _table_with_hf_metadata(ds, ds._data.table)
    n_rows = len(raw_tbl)
    cpu_budget = max(1, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1))
    if num_files is None:
        # Use parallel shard files of >=64 MiB each when the table is large; single file for small datasets.
        target_files = max(1, raw_tbl.nbytes // (64 * 1024 * 1024))
        n_files = min(cpu_budget, target_files, n_rows)
    else:
        n_files = max(1, min(num_files, n_rows))

    base, rem = divmod(n_rows, n_files)
    jobs: list[tuple[int, int, str, str]] = []
    pos = 0
    for idx in range(n_files):
        sz = base + (1 if idx < rem else 0)
        if sz > 0:
            fname = f"data-{idx:05d}-of-{n_files:05d}.arrow"
            jobs.append((pos, sz, os.path.join(dest_dir, fname), fname))
            pos += sz

    if len(jobs) == 1:
        s_pos, s_sz, fpath, _ = jobs[0]
        _write_arrow_ipc_table(raw_tbl.slice(s_pos, s_sz), fpath)
    else:
        def _run(job: tuple[int, int, str, str]) -> int:
            s_pos, s_sz, fpath, _ = job
            return _write_arrow_ipc_table(raw_tbl.slice(s_pos, s_sz), fpath)

        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            list(pool.map(_run, jobs))

    _write_hf_dataset_sidecars(ds, dest_dir, [j[3] for j in jobs])
    return True


def fast_save_dataset_dict_to_disk(splits: dict[str, Dataset], output_dir: str) -> bool:
    """Write a ``DatasetDict`` directory using :func:`fast_save_dataset_to_disk` for every split."""
    if not fast_save_disk_enabled() or not splits or not all(_can_fast_save_dataset(ds) for ds in splits.values()):
        return False
    os.makedirs(output_dir, exist_ok=True)
    for split_name, ds in splits.items():
        if not fast_save_dataset_to_disk(ds, os.path.join(output_dir, split_name)):
            return False
    with open(os.path.join(output_dir, "dataset_dict.json"), "w", encoding="utf-8") as f:
        json.dump({"splits": list(splits.keys())}, f)
    return True


def fast_write_shards(
    dataset: Dataset,
    shard_specs: list[tuple[int, int, int, str]],
) -> list[int] | None:
    """Write ``shard_dataset`` output folders concurrently via zero-copy PyArrow IPC slices.

    ``shard_specs`` entries are ``(shard_id, start_idx, shard_size, shard_folder)``.
    Returns per-shard directory byte sizes or ``None`` if the dataset requires standard HF ``save_to_disk``.
    """
    if not shard_specs or not _can_fast_save_dataset(dataset):
        return None
    raw_tbl = _table_with_hf_metadata(dataset, dataset._data.table)
    cpu_budget = max(1, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1))
    workers = min(cpu_budget, len(shard_specs))

    def _write_shard(spec: tuple[int, int, int, str]) -> int:
        shard_id, start_idx, shard_size, folder = spec
        os.makedirs(folder, exist_ok=True)
        fname = "data-00000-of-00001.arrow"
        _write_arrow_ipc_table(raw_tbl.slice(start_idx, shard_size), os.path.join(folder, fname))
        fp = hashlib.md5(f"{dataset._fingerprint}:shard:{shard_id}:{start_idx}:{shard_size}".encode()).hexdigest()[:16]
        _write_hf_dataset_sidecars(dataset, folder, [fname], fingerprint=fp)
        return sum(os.path.getsize(os.path.join(folder, f)) for f in os.listdir(folder))

    if workers <= 1:
        return [_write_shard(spec) for spec in shard_specs]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_write_shard, shard_specs))

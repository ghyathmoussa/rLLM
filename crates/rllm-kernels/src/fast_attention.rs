//! Planning and FFI for the fast PagedAttention reads.
//!
//! A prompt chunk gathers its sequence's cached keys and values once and runs as
//! matrix multiplications. Short query runs, such as decode steps, use a kernel
//! that splits the context over many thread blocks.

use rllm_core::dtype::DType;

/// Query runs of at least this many tokens use matrix multiplication.
pub const GEMM_MIN_TOKENS: usize = 8;
/// Upper bound on the attention score matrix held at once.
pub const MAX_SCORE_BYTES: usize = 256 << 20;
/// Upper bound on the query tokens multiplied at once.
pub const MAX_STEP_TOKENS: usize = 512;
/// Upper bound on the partial results held at once by the split kernel.
pub const MAX_PARTIAL_BYTES: usize = 64 << 20;
/// Keys handled by one thread block. Keep in sync with `SPLIT_KEYS` in the kernel.
const SPLIT_KEYS: usize = 256;
/// Floats stored before each partial output. Keep in sync with `PARTIAL_HEADER`.
const PARTIAL_HEADER: usize = 2;

/// Element encoding of a KV cache, matching the constants in `fast_attention.cu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum CacheEncoding {
    F16 = 0,
    Fp8E4M3 = 1,
    Fp8E5M2 = 2,
    Int8 = 3,
}

impl CacheEncoding {
    /// Encoding used by a cache dtype. BF16 caches store F16 values.
    pub fn from_dtype(dtype: DType) -> Option<Self> {
        match dtype {
            DType::F16 | DType::BF16 => Some(Self::F16),
            DType::FP8E4M3 => Some(Self::Fp8E4M3),
            DType::FP8E5M2 => Some(Self::Fp8E5M2),
            DType::INT8 => Some(Self::Int8),
            _ => None,
        }
    }
}

/// Head layout and cache block size of one attention layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionShape {
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
}

impl AttentionShape {
    /// Query tokens multiplied at once, so that their scores over `seq_len` keys
    /// fit in [`MAX_SCORE_BYTES`].
    pub fn tokens_per_step(&self, seq_len: usize) -> usize {
        (MAX_SCORE_BYTES / (self.num_q_heads * seq_len * 2).max(1)).clamp(1, MAX_STEP_TOKENS)
    }

    /// Thread blocks needed per query head to cover `visible` keys.
    pub fn splits(visible: usize) -> usize {
        visible.div_ceil(SPLIT_KEYS).max(1)
    }

    /// Bytes of partial results for one query token.
    fn partial_bytes(&self, visible: usize) -> usize {
        self.num_q_heads * Self::splits(visible) * (PARTIAL_HEADER + self.head_dim) * 4
    }

    /// Floats of partial results for `items` query tokens.
    pub fn partial_len(&self, items: usize, splits: usize) -> usize {
        items * self.num_q_heads * splits * (PARTIAL_HEADER + self.head_dim)
    }

    /// Query tokens whose partial results fit in [`MAX_PARTIAL_BYTES`].
    pub fn items_per_step(&self, visible: usize) -> usize {
        (MAX_PARTIAL_BYTES / self.partial_bytes(visible).max(1)).max(1)
    }

    /// Peak temporary GPU memory of one layer's read for contexts up to
    /// `max_seq_len`.
    pub fn scratch_bytes(&self, max_seq_len: usize) -> usize {
        // The score matrix peaks at its bound for some context up to the maximum,
        // unless even the longest one stays below it.
        let row = self.num_q_heads * max_seq_len * 2;
        let scores = (row * MAX_STEP_TOKENS).min(MAX_SCORE_BYTES).max(row);
        let gathered = 2 * self.num_kv_heads * self.head_dim * max_seq_len * 2;
        // Regrouped queries, and outputs before they are put back in token order.
        let rows = 2 * MAX_STEP_TOKENS * self.num_q_heads * self.head_dim * 2;
        // The item triples coexist with the partials. The most items fit at
        // one split; longer contexts only reduce this metadata allocation.
        let item_bytes = self.items_per_step(1) * 3 * std::mem::size_of::<i32>();
        let split_bytes = MAX_PARTIAL_BYTES.max(self.partial_bytes(max_seq_len)) + item_bytes;
        (scores + gathered + rows).max(split_bytes)
    }
}

/// A run of consecutive query tokens from one sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptChunk {
    pub seq: usize,
    pub first_token: usize,
    pub tokens: usize,
    /// Total keys of the sequence, including this chunk.
    pub seq_len: usize,
    /// Tokens to multiply at once.
    pub step: usize,
}

/// How the query tokens of one batch are computed.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct AttentionPlan {
    /// Chunks computed by matrix multiplication.
    pub chunks: Vec<PromptChunk>,
    /// `[token, sequence, visible keys]` of every other query token, sorted by
    /// visible keys so that one long context does not inflate the others.
    pub items: Vec<[i32; 3]>,
}

impl AttentionPlan {
    /// Plan a batch. `block_tables` is `[num_seqs, max_num_blocks_per_seq]`.
    pub fn new(
        shape: &AttentionShape,
        seq_lens: &[i32],
        query_start_loc: &[i32],
        block_tables: &[i32],
        max_num_blocks_per_seq: usize,
    ) -> Self {
        let mut plan = Self::default();
        for (seq, (&seq_len, query)) in seq_lens.iter().zip(query_start_loc.windows(2)).enumerate()
        {
            let (first_token, end) = (query[0] as usize, query[1] as usize);
            let (seq_len, tokens) = (seq_len as usize, end - first_token);
            let table = &block_tables[seq * max_num_blocks_per_seq..][..max_num_blocks_per_seq];
            // The split kernel skips missing blocks; the gather needs all of them.
            let complete = table
                .get(..seq_len.div_ceil(shape.block_size))
                .is_some_and(|blocks| blocks.iter().all(|&block| block >= 0));
            if tokens >= GEMM_MIN_TOKENS && complete && shape.num_q_heads % shape.num_kv_heads == 0
            {
                let step = shape.tokens_per_step(seq_len);
                plan.chunks.push(PromptChunk { seq, first_token, tokens, seq_len, step });
            } else {
                let prefix = seq_len - tokens;
                plan.items.extend((0..tokens).map(|position| {
                    [(first_token + position) as i32, seq as i32, (prefix + position + 1) as i32]
                }));
            }
        }
        plan.items.sort_by_key(|item| item[2]);
        plan
    }
}

#[cfg(has_cuda)]
mod ffi {
    use std::ffi::{c_int, c_void};

    unsafe extern "C" {
        pub fn rllm_attention_gather(
            output: *mut u16,
            cache: *const c_void,
            block_table: *const i32,
            seq_len: i64,
            num_kv_heads: i64,
            head_dim: i64,
            block_size: i64,
            encoding: i32,
            scales: *const f32,
            stream: usize,
        ) -> c_int;

        pub fn rllm_attention_regroup(
            output: *mut u16,
            input: *const u16,
            tokens: i64,
            num_q_heads: i64,
            head_dim: i64,
            scale: f32,
            to_grouped: i32,
            stream: usize,
        ) -> c_int;

        pub fn rllm_attention_causal_softmax(
            scores: *mut u16,
            rows: i64,
            tokens: i64,
            seq_len: i64,
            first_visible: i64,
            stream: usize,
        ) -> c_int;

        pub fn rllm_attention_split(
            output: *mut u16,
            partials: *mut f32,
            query: *const u16,
            key_cache: *const c_void,
            value_cache: *const c_void,
            block_tables: *const i32,
            items: *const i32,
            num_items: i64,
            num_splits: i64,
            num_q_heads: i64,
            num_kv_heads: i64,
            head_dim: i64,
            block_size: i64,
            max_num_blocks_per_seq: i64,
            scale: f32,
            encoding: i32,
            k_scales: *const f32,
            v_scales: *const f32,
            stream: usize,
        ) -> c_int;
    }
}

#[cfg(has_cuda)]
pub use launch::*;

/// Asynchronous kernel launches. Every pointer is a device pointer and `stream`
/// is a raw CUDA stream.
#[cfg(has_cuda)]
mod launch {
    use std::ffi::c_void;

    use super::{AttentionShape, CacheEncoding, ffi};
    use crate::cuda::CudaKernelError;

    fn check(rc: i32) -> Result<(), CudaKernelError> {
        if rc == 0 { Ok(()) } else { Err(CudaKernelError::KernelError { code: rc }) }
    }

    /// Copy one sequence's cached keys or values to F16
    /// `[num_kv_heads, head_dim, seq_len]`. INT8 caches need `scales`, the
    /// `[num_kv_heads, head_dim]` table they were written with; others ignore it.
    ///
    /// # Safety
    /// `block_table` must hold a valid block for each of the `seq_len` keys, and
    /// all pointers must stay valid until the stream reaches this kernel's end.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attention_gather(
        output: *mut u16,
        cache: *const c_void,
        block_table: *const i32,
        seq_len: usize,
        shape: &AttentionShape,
        encoding: CacheEncoding,
        scales: *const f32,
        stream: usize,
    ) -> Result<(), CudaKernelError> {
        check(unsafe {
            ffi::rllm_attention_gather(
                output,
                cache,
                block_table,
                seq_len as i64,
                shape.num_kv_heads as i64,
                shape.head_dim as i64,
                shape.block_size as i64,
                encoding as i32,
                scales,
                stream,
            )
        })
    }

    /// Multiply by `scale` while reordering `[tokens, num_q_heads, head_dim]` to
    /// `[num_q_heads, tokens, head_dim]` (`to_grouped`) or back.
    ///
    /// # Safety
    /// Both pointers must cover `tokens * num_q_heads * head_dim` F16 values, not
    /// overlap, and stay valid until the stream reaches this kernel's end.
    pub unsafe fn attention_regroup(
        output: *mut u16,
        input: *const u16,
        tokens: usize,
        shape: &AttentionShape,
        scale: f32,
        to_grouped: bool,
        stream: usize,
    ) -> Result<(), CudaKernelError> {
        check(unsafe {
            ffi::rllm_attention_regroup(
                output,
                input,
                tokens as i64,
                shape.num_q_heads as i64,
                shape.head_dim as i64,
                scale,
                i32::from(to_grouped),
                stream,
            )
        })
    }

    /// In-place softmax over F16 `[rows, seq_len]` scores, where row `r` sees
    /// `first_visible + r % tokens` keys and the rest become zero.
    ///
    /// # Safety
    /// `scores` must cover `rows * seq_len` F16 values and stay valid until the
    /// stream reaches this kernel's end.
    pub unsafe fn attention_causal_softmax(
        scores: *mut u16,
        rows: usize,
        tokens: usize,
        seq_len: usize,
        first_visible: usize,
        stream: usize,
    ) -> Result<(), CudaKernelError> {
        check(unsafe {
            ffi::rllm_attention_causal_softmax(
                scores,
                rows as i64,
                tokens as i64,
                seq_len as i64,
                first_visible as i64,
                stream,
            )
        })
    }

    /// Attention for individual query tokens. `items` holds
    /// `[token, sequence, visible keys]` and `partials` is scratch space of
    /// [`AttentionShape::partial_len`] floats. The scale tables are the same as in
    /// [`attention_gather`].
    ///
    /// # Safety
    /// `num_splits` must cover the visible keys of every item, and all pointers
    /// must stay valid until the stream reaches the kernels' end.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attention_split(
        output: *mut u16,
        partials: *mut f32,
        query: *const u16,
        (key_cache, value_cache): (*const c_void, *const c_void),
        block_tables: *const i32,
        max_num_blocks_per_seq: usize,
        items: *const i32,
        num_items: usize,
        num_splits: usize,
        shape: &AttentionShape,
        scale: f32,
        encoding: CacheEncoding,
        (k_scales, v_scales): (*const f32, *const f32),
        stream: usize,
    ) -> Result<(), CudaKernelError> {
        check(unsafe {
            ffi::rllm_attention_split(
                output,
                partials,
                query,
                key_cache,
                value_cache,
                block_tables,
                items,
                num_items as i64,
                num_splits as i64,
                shape.num_q_heads as i64,
                shape.num_kv_heads as i64,
                shape.head_dim as i64,
                shape.block_size as i64,
                max_num_blocks_per_seq as i64,
                scale,
                encoding as i32,
                k_scales,
                v_scales,
                stream,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: AttentionShape =
        AttentionShape { num_q_heads: 16, num_kv_heads: 8, head_dim: 128, block_size: 16 };

    #[test]
    fn long_chunks_use_gemm_and_single_tokens_use_items() {
        // Sequence 0: 40 of 100 tokens are new. Sequence 1: one decode token.
        // Sequence 2: a two-token chunk after 10 cached tokens.
        let mut tables = vec![0i32; 3 * 8];
        tables[7] = -1; // Past the end of sequence 0, so irrelevant.
        let plan = AttentionPlan::new(&SHAPE, &[100, 50, 12], &[0, 40, 41, 43], &tables, 8);
        assert_eq!(
            plan.chunks,
            [PromptChunk { seq: 0, first_token: 0, tokens: 40, seq_len: 100, step: 512 }]
        );
        assert_eq!(plan.items, [[41, 2, 11], [42, 2, 12], [40, 1, 50]]);
    }

    #[test]
    fn chunks_with_missing_blocks_or_uneven_heads_use_items() {
        let plan = AttentionPlan::new(&SHAPE, &[64], &[0, 40], &[-1, 1, 2, 3], 4);
        assert!(plan.chunks.is_empty());
        assert_eq!(plan.items.len(), 40);
        let uneven = AttentionShape { num_q_heads: 6, num_kv_heads: 4, ..SHAPE };
        assert!(AttentionPlan::new(&uneven, &[64], &[0, 40], &[0, 1, 2, 3], 4).chunks.is_empty());
    }

    #[test]
    fn scratch_includes_split_item_metadata() {
        for visible in [1, 256, 257, 131_072] {
            let items = SHAPE.items_per_step(visible);
            let live = SHAPE.partial_len(items, AttentionShape::splits(visible)) * 4
                + items * 3 * std::mem::size_of::<i32>();
            assert!(SHAPE.scratch_bytes(visible) >= live);
        }
    }

    #[test]
    fn steps_stay_within_the_memory_bounds() {
        for seq_len in [1, 2048, 43_008, 131_072] {
            let tokens = SHAPE.tokens_per_step(seq_len);
            assert!(tokens * SHAPE.num_q_heads * seq_len * 2 <= MAX_SCORE_BYTES);
            let items = SHAPE.items_per_step(seq_len);
            let partials = SHAPE.partial_len(items, AttentionShape::splits(seq_len)) * 4;
            assert!(partials <= MAX_PARTIAL_BYTES);
            assert!(SHAPE.scratch_bytes(seq_len) >= partials);
        }
        // A context too long for the bound still advances one token at a time.
        assert_eq!(SHAPE.tokens_per_step(1 << 30), 1);
    }
}

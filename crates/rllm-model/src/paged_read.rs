//! Reads for [`PagedAttentionOp`]: attention of the query tokens over the paged
//! KV cache, after the batch's own keys and values were written to it.

use std::ffi::c_void;

use candle_core::{
    CudaDevice, CudaStorage, Error, Layout, Result,
    backend::BackendStorage,
    cuda_backend::cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut},
};
use half::f16;
use rllm_kernels::fast_attention::{
    AttentionPlan, AttentionShape, CacheEncoding, PromptChunk, attention_causal_softmax,
    attention_gather, attention_regroup, attention_split,
};

use crate::layers::PagedAttentionOp;

/// Device addresses shared by all reads of one batch.
pub(crate) struct ReadPointers {
    pub(crate) query: *const u16,
    pub(crate) output: *mut u16,
    pub(crate) block_tables: *const i32,
}

fn kernel_error(error: impl std::fmt::Display) -> Error {
    Error::Msg(error.to_string())
}

impl PagedAttentionOp {
    /// Fill the output for every query token of the batch.
    pub(crate) fn read_cache(&self, device: &CudaDevice, pointers: &ReadPointers) -> Result<()> {
        let encoding = CacheEncoding::from_dtype(self.cache_dtype).ok_or_else(|| {
            Error::Msg(format!("paged attention: unsupported cache dtype {:?}", self.cache_dtype))
        })?;
        let shape = AttentionShape {
            num_q_heads: self.num_q_heads as usize,
            num_kv_heads: self.num_kv_heads as usize,
            head_dim: self.head_dim as usize,
            block_size: self.block_size as usize,
        };
        let plan = AttentionPlan::new(
            &shape,
            &self.seq_lens,
            &self.query_start_loc,
            &self.block_tables_flat,
            self.max_num_blocks_per_seq as usize,
        );
        self.run_plan(device, pointers, &shape, encoding, &plan)
    }

    fn run_plan(
        &self,
        device: &CudaDevice,
        pointers: &ReadPointers,
        shape: &AttentionShape,
        encoding: CacheEncoding,
        plan: &AttentionPlan,
    ) -> Result<()> {
        for chunk in &plan.chunks {
            self.read_chunk(device, pointers, shape, encoding, chunk)?;
        }
        self.read_items(device, pointers, shape, encoding, &plan.items)
    }

    /// Prompt chunk: gather the sequence's keys and values, then multiply.
    fn read_chunk(
        &self,
        device: &CudaDevice,
        pointers: &ReadPointers,
        shape: &AttentionShape,
        encoding: CacheEncoding,
        chunk: &PromptChunk,
    ) -> Result<()> {
        let &AttentionShape { num_q_heads, num_kv_heads, head_dim, .. } = shape;
        let seq_len = chunk.seq_len;
        let stream = device.cuda_stream();
        let raw_stream = stream.cu_stream() as usize;

        let gather = |cache: usize, scales: usize| -> Result<CudaStorage> {
            let mut buffer = unsafe { device.alloc::<f16>(num_kv_heads * head_dim * seq_len)? };
            {
                let (target, _guard) = buffer.device_ptr_mut(&stream);
                let table = chunk.seq * self.max_num_blocks_per_seq as usize;
                unsafe {
                    attention_gather(
                        target as *mut u16,
                        cache as *const c_void,
                        pointers.block_tables.add(table),
                        seq_len,
                        shape,
                        encoding,
                        scales as *const f32,
                        raw_stream,
                    )
                }
                .map_err(kernel_error)?;
            }
            Ok(CudaStorage::wrap_cuda_slice(buffer, device.clone()))
        };
        // Both are [num_kv_heads, head_dim, seq_len]: keys are already transposed
        // for query x key, and values are used through a transposed layout.
        let keys = gather(self.key_cache, self.k_scales)?;
        let values = gather(self.value_cache, self.v_scales)?;
        let keys_layout = Layout::contiguous((num_kv_heads, head_dim, seq_len));
        let values_layout = keys_layout.transpose(1, 2)?;

        let token_stride = num_q_heads * head_dim;
        let prefix = seq_len - chunk.tokens;
        for start in (0..chunk.tokens).step_by(chunk.step) {
            let tokens = chunk.step.min(chunk.tokens - start);
            // Query heads sharing a KV head become extra rows of its matrix.
            let rows = num_q_heads / num_kv_heads * tokens;
            let first = (chunk.first_token + start) * token_stride;

            let mut query = unsafe { device.alloc::<f16>(tokens * token_stride)? };
            {
                let (target, _guard) = query.device_ptr_mut(&stream);
                unsafe {
                    attention_regroup(
                        target as *mut u16,
                        pointers.query.add(first),
                        tokens,
                        shape,
                        self.scale,
                        true,
                        raw_stream,
                    )
                }
                .map_err(kernel_error)?;
            }
            let query = CudaStorage::wrap_cuda_slice(query, device.clone());
            let mut scores = query.matmul(
                &keys,
                (num_kv_heads, rows, seq_len, head_dim),
                &Layout::contiguous((num_kv_heads, rows, head_dim)),
                &keys_layout,
            )?;
            {
                let slice: &mut CudaSlice<f16> = scores.as_cuda_slice_mut()?;
                let (target, _guard) = slice.device_ptr_mut(&stream);
                unsafe {
                    attention_causal_softmax(
                        target as *mut u16,
                        num_kv_heads * rows,
                        tokens,
                        seq_len,
                        prefix + start + 1,
                        raw_stream,
                    )
                }
                .map_err(kernel_error)?;
            }
            let grouped = scores.matmul(
                &values,
                (num_kv_heads, rows, head_dim, seq_len),
                &Layout::contiguous((num_kv_heads, rows, seq_len)),
                &values_layout,
            )?;
            let slice: &CudaSlice<f16> = grouped.as_cuda_slice()?;
            let (source, _guard) = slice.device_ptr(&stream);
            unsafe {
                attention_regroup(
                    pointers.output.add(first),
                    source as *const u16,
                    tokens,
                    shape,
                    1.0,
                    false,
                    raw_stream,
                )
            }
            .map_err(kernel_error)?;
        }
        Ok(())
    }

    /// Individual query tokens: split each context over many thread blocks.
    fn read_items(
        &self,
        device: &CudaDevice,
        pointers: &ReadPointers,
        shape: &AttentionShape,
        encoding: CacheEncoding,
        items: &[[i32; 3]],
    ) -> Result<()> {
        // Sorted by visible keys, so the last item bounds the others.
        let Some(longest) = items.last() else { return Ok(()) };
        let stream = device.cuda_stream();
        for batch in items.chunks(shape.items_per_step(longest[2] as usize)) {
            let splits = AttentionShape::splits(batch[batch.len() - 1][2] as usize);
            let items_dev = device.clone_htod(batch.as_flattened())?;
            let mut partials =
                unsafe { device.alloc::<f32>(shape.partial_len(batch.len(), splits))? };
            let (items_ptr, _items_guard) = items_dev.device_ptr(&stream);
            let (partials_ptr, _partials_guard) = partials.device_ptr_mut(&stream);
            unsafe {
                attention_split(
                    pointers.output,
                    partials_ptr as *mut f32,
                    pointers.query,
                    (self.key_cache as *const c_void, self.value_cache as *const c_void),
                    pointers.block_tables,
                    self.max_num_blocks_per_seq as usize,
                    items_ptr as *const i32,
                    batch.len(),
                    splits,
                    shape,
                    self.scale,
                    encoding,
                    (self.k_scales as *const f32, self.v_scales as *const f32),
                    stream.cu_stream() as usize,
                )
            }
            .map_err(kernel_error)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{DType as TensorType, Device, Storage, Tensor};
    use rllm_core::dtype::DType;
    use rllm_kernels::fp8::{float_to_fp8_reference, fp8_to_float_reference};

    use super::*;

    const BLOCK: usize = 16;

    struct Random(u32);

    impl Random {
        /// Uniform values in [-2, 2).
        fn values(&mut self, len: usize) -> Vec<f32> {
            (0..len)
                .map(|_| {
                    self.0 ^= self.0 << 13;
                    self.0 ^= self.0 >> 17;
                    self.0 ^= self.0 << 5;
                    self.0 as f32 / u32::MAX as f32 * 4.0 - 2.0
                })
                .collect()
        }
    }

    /// Encode `values`, `[blocks, heads, dim, BLOCK]`, for the cache with one INT8
    /// scale per (head, channel). Returns the raw bytes and what they decode to.
    fn encode(values: &[f32], dtype: DType, scales: &[f32]) -> (Vec<u8>, Vec<f32>) {
        match dtype {
            DType::F16 => {
                let halves: Vec<f16> = values.iter().map(|&v| f16::from_f32(v)).collect();
                (
                    halves.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    halves.iter().map(|v| v.to_f32()).collect(),
                )
            }
            DType::INT8 => {
                let scale = |i: usize| scales[i / BLOCK % scales.len()];
                let ints: Vec<i8> =
                    values.iter().enumerate().map(|(i, v)| (v / scale(i)).round() as i8).collect();
                (
                    ints.iter().map(|&v| v as u8).collect(),
                    ints.iter().enumerate().map(|(i, &v)| v as f32 * scale(i)).collect(),
                )
            }
            _ => {
                let e5m2 = dtype == DType::FP8E5M2;
                let bytes: Vec<u8> =
                    values.iter().map(|&v| float_to_fp8_reference(v, e5m2)).collect();
                let decoded = bytes.iter().map(|&v| fp8_to_float_reference(v, e5m2)).collect();
                (bytes, decoded)
            }
        }
    }

    fn device_pointer(tensor: &Tensor) -> usize {
        let (storage, layout) = tensor.storage_and_layout();
        assert_eq!(layout.start_offset(), 0);
        let Storage::Cuda(storage) = &*storage else { panic!("expected a CUDA tensor") };
        let stream = storage.device.cuda_stream();
        match tensor.dtype() {
            TensorType::F16 => {
                storage.as_cuda_slice::<f16>().unwrap().device_ptr(&stream).0 as usize
            }
            TensorType::F32 => {
                storage.as_cuda_slice::<f32>().unwrap().device_ptr(&stream).0 as usize
            }
            TensorType::U8 => storage.as_cuda_slice::<u8>().unwrap().device_ptr(&stream).0 as usize,
            TensorType::I32 => {
                storage.as_cuda_slice::<i32>().unwrap().device_ptr(&stream).0 as usize
            }
            other => panic!("unexpected dtype {other:?}"),
        }
    }

    /// Run a mixed batch through the planned reads and return the largest error
    /// against a direct F32 computation. `step` overrides the tokens per multiply.
    fn worst_error(
        device: &Device,
        dtype: DType,
        (q_heads, kv_heads, dim): (usize, usize, usize),
        step: Option<usize>,
    ) -> f32 {
        // (total keys, query tokens): a chunk after a cached prefix, a decode step,
        // a whole prompt, a short chunk, and a decode step on a tiny context.
        let sequences = [(700usize, 300usize), (523, 1), (45, 45), (1000, 5), (3, 1)];
        let table_len = 63;
        let num_blocks = sequences.len() * table_len;
        let mut random = Random(0x9e37_79b9);
        let cache_len = num_blocks * kv_heads * dim * BLOCK;
        // Values reach 2, so scales from 0.016 up never clip.
        let mut scales = || -> Vec<f32> {
            random.values(kv_heads * dim).iter().map(|v| 0.02 + v.abs() * 0.01).collect()
        };
        let (k_scales, v_scales) = (scales(), scales());
        let (key_bytes, keys) = encode(&random.values(cache_len), dtype, &k_scales);
        let (value_bytes, values) = encode(&random.values(cache_len), dtype, &v_scales);
        let tokens: usize = sequences.iter().map(|s| s.1).sum();
        let query: Vec<f16> =
            random.values(tokens * q_heads * dim).into_iter().map(f16::from_f32).collect();

        // Scatter each sequence over the cache; entries past its end stay unused.
        let mut tables = vec![-1i32; num_blocks];
        let mut starts = vec![0i32];
        for (seq, &(keys, new)) in sequences.iter().enumerate() {
            for block in 0..keys.div_ceil(BLOCK) {
                tables[seq * table_len + block] =
                    ((seq * table_len + block) * 101 % num_blocks) as i32;
            }
            starts.push(starts[seq] + new as i32);
        }

        let cuda = device.as_cuda_device().unwrap();
        let upload = |bytes: &[u8]| Tensor::from_slice(bytes, bytes.len(), device).unwrap();
        let key_cache = upload(&key_bytes);
        let value_cache = upload(&value_bytes);
        let scale_table =
            |scales: &[f32]| Tensor::from_slice(scales, scales.len(), device).unwrap();
        let (k_scales_dev, v_scales_dev) = (scale_table(&k_scales), scale_table(&v_scales));
        let query_dev = Tensor::from_slice(&query, query.len(), device).unwrap();
        let output = query_dev.zeros_like().unwrap();
        let tables_dev = Tensor::from_slice(&tables, tables.len(), device).unwrap();
        let op = PagedAttentionOp {
            key_cache: device_pointer(&key_cache),
            value_cache: device_pointer(&value_cache),
            cache_dtype: dtype,
            k_scales: device_pointer(&k_scales_dev),
            v_scales: device_pointer(&v_scales_dev),
            num_blocks: num_blocks as i64,
            block_size: BLOCK as i64,
            num_q_heads: q_heads as i64,
            num_kv_heads: kv_heads as i64,
            head_dim: dim as i64,
            num_tokens: tokens as i64,
            num_seqs: sequences.len() as i64,
            max_num_blocks_per_seq: table_len as i64,
            scale: 1.0 / (dim as f32).sqrt(),
            slot_mapping: Vec::new(),
            block_tables_flat: tables.clone(),
            seq_lens: sequences.iter().map(|s| s.0 as i32).collect(),
            query_start_loc: starts,
            preallocated_meta: None,
        };
        let pointers = ReadPointers {
            query: device_pointer(&query_dev) as *const u16,
            output: device_pointer(&output) as *mut u16,
            block_tables: device_pointer(&tables_dev) as *const i32,
        };
        let shape = AttentionShape {
            num_q_heads: q_heads,
            num_kv_heads: kv_heads,
            head_dim: dim,
            block_size: BLOCK,
        };
        let mut plan =
            AttentionPlan::new(&shape, &op.seq_lens, &op.query_start_loc, &tables, table_len);
        assert_eq!(plan.items.len(), if q_heads % kv_heads == 0 { 7 } else { tokens });
        for chunk in &mut plan.chunks {
            chunk.step = step.unwrap_or(chunk.step);
        }
        let encoding = CacheEncoding::from_dtype(dtype).unwrap();
        op.run_plan(cuda, &pointers, &shape, encoding, &plan).unwrap();
        let actual = output.to_vec1::<f16>().unwrap();

        // Compute exactly the same queries through the split path, including
        // those the planner assigned to GEMM. Keep the cache and query fixed.
        let mut all_items = Vec::with_capacity(tokens);
        for (seq, &(total, new)) in sequences.iter().enumerate() {
            for offset in 0..new {
                all_items.push([
                    op.query_start_loc[seq] + offset as i32,
                    seq as i32,
                    (total - new + offset + 1) as i32,
                ]);
            }
        }
        all_items.sort_by_key(|item| item[2]);
        op.read_items(cuda, &pointers, &shape, encoding, &all_items).unwrap();
        let split = output.to_vec1::<f16>().unwrap();
        for (matrix, split) in actual.iter().zip(&split) {
            assert!(matrix.is_finite() && split.is_finite());
            // Each may be 5e-3 from the direct result, in opposite directions.
            assert!((matrix.to_f32() - split.to_f32()).abs() <= 1e-2);
        }

        // The three-key sequence is computed alone, then with a 1000-key
        // neighbour above. This changes num_splits from one to four.
        let short = *all_items.iter().find(|item| item[1] == 4).unwrap();
        assert_eq!(short[2], 3);
        op.read_items(cuda, &pointers, &shape, encoding, &[short]).unwrap();
        let alone = output.to_vec1::<f16>().unwrap();
        let first = short[0] as usize * q_heads * dim;
        for index in first..first + q_heads * dim {
            assert_eq!(
                alone[index].to_bits(),
                split[index].to_bits(),
                "split output depends on a longer neighbour at {index}"
            );
        }

        let mut worst = 0.0f32;
        let mut token = 0;
        for (seq, &(total, new)) in sequences.iter().enumerate() {
            for visible in total - new + 1..=total {
                for head in 0..q_heads {
                    let first = (token * q_heads + head) * dim;
                    let at = |position: usize, d: usize| {
                        let block = tables[seq * table_len + position / BLOCK] as usize;
                        ((block * kv_heads + head * kv_heads / q_heads) * dim + d) * BLOCK
                            + position % BLOCK
                    };
                    let logits: Vec<f32> = (0..visible)
                        .map(|p| {
                            (0..dim)
                                .map(|d| query[first + d].to_f32() * keys[at(p, d)])
                                .sum::<f32>()
                                * op.scale
                        })
                        .collect();
                    let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let weights: Vec<f32> = logits.iter().map(|l| (l - peak).exp()).collect();
                    let sum: f32 = weights.iter().sum();
                    for d in 0..dim {
                        let want =
                            (0..visible).map(|p| weights[p] * values[at(p, d)]).sum::<f32>() / sum;
                        let error = (actual[first + d].to_f32() - want)
                            .abs()
                            .max((split[first + d].to_f32() - want).abs());
                        worst = if error.is_nan() { f32::INFINITY } else { worst.max(error) };
                    }
                }
                token += 1;
            }
        }
        worst
    }

    #[test]
    fn mixed_batches_match_a_direct_computation() {
        let device = Device::new_cuda_with_stream(0).unwrap();
        let mut failures = Vec::new();
        let mut check = |dtype, heads, step| {
            let error = worst_error(&device, dtype, heads, step);
            println!("{dtype:?} {heads:?} step={step:?} error={error}");
            if error > 5e-3 {
                failures.push(format!("{dtype:?} {heads:?} step={step:?} error={error}"));
            }
        };
        for dtype in [DType::F16, DType::FP8E4M3, DType::FP8E5M2, DType::INT8] {
            check(dtype, (8, 2, 64), None);
        }
        // Equal heads, sizes that are not powers of two, more dimensions than
        // threads, and head counts that do not divide evenly.
        for heads in [(4, 4, 48), (4, 2, 80), (2, 1, 192), (6, 4, 64)] {
            check(DType::F16, heads, None);
        }
        // Chunks multiplied in several steps, with an uneven last one.
        check(DType::F16, (8, 2, 64), Some(77));
        assert!(failures.is_empty(), "{failures:#?}");
    }
}

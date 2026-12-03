// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Single-query attention over packed Turbo4 rows. Partial reductions use
//! the already budgeted prefill scratch while the model is decoding.
use super::kv_quant::{KvFormat, rotate, unrotate};
use crate::riir::backend::gpu::metal::{MetalContext, MetalError};
use crate::riir::variants::Variant;
use metal::{BufferRef, MTLSize};

const ROWS: usize = 64;

#[allow(clippy::too_many_arguments)]
pub(super) fn attend(
    metal: &mut MetalContext,
    variant: &Variant,
    len: usize,
    q: &[f32],
    gate: Option<&[f32]>,
    keys: &BufferRef,
    values: &BufferRef,
    query: &BufferRef,
    scratch: &BufferRef,
    output: &BufferRef,
    out: &mut [f32],
) -> Result<bool, MetalError> {
    let heads = variant.num_attn_heads;
    let hd = variant.head_dim;
    let tiles = len.div_ceil(ROWS);
    let coordinates = heads * hd;
    let packed_bytes = len * KvFormat::Turbo4.row_bytes(variant);
    if hd != 256
        || len == 0
        || q.len() != coordinates
        || out.len() != coordinates
        || gate.is_some_and(|g| g.len() != coordinates)
        || query.length() < (coordinates * 4) as u64
        || output.length() < (coordinates * 4) as u64
        || keys.length() < packed_bytes as u64
        || values.length() < packed_bytes as u64
        || scratch.length() < (heads * tiles * (hd + 2) * 4) as u64
    {
        return Ok(false);
    }
    let dims = [
        len as u32,
        heads as u32,
        variant.num_kv_heads as u32,
        tiles as u32,
        ROWS as u32,
    ];
    // The calling layer waited for its projection command buffer. These shared
    // buffers are exclusively used by this invocation until its command completes.
    let rotated =
        unsafe { std::slice::from_raw_parts_mut(query.contents().cast::<f32>(), q.len()) };
    for (x, y) in q.chunks_exact(hd).zip(rotated.chunks_exact_mut(hd)) {
        rotate(x, y);
    }
    let parts = metal.pipeline("turbo4_decode_parts")?.to_owned();
    let merge = metal.pipeline("turbo4_decode_merge")?.to_owned();
    let queue = metal.queue_clone();
    let cb = queue.new_command_buffer();
    for (pipeline, buffers, groups) in [
        (&parts, &[query, keys, values, scratch][..], tiles * heads),
        (&merge, &[scratch, output][..], heads),
    ] {
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipeline);
        for (i, buf) in buffers.iter().enumerate() {
            enc.set_buffer(i as u64, Some(*buf), 0);
        }
        enc.set_bytes(4, std::mem::size_of_val(&dims) as u64, dims.as_ptr().cast());
        enc.dispatch_thread_groups(MTLSize::new(groups as u64, 1, 1), MTLSize::new(32, 1, 1));
        enc.end_encoding();
    }
    metal.commit_and_wait_labeled(cb, "full_attn.turbo4_decode");
    // The Metal pass produced the result in the rotated quantizer basis.
    let result = unsafe { std::slice::from_raw_parts(output.contents().cast::<f32>(), out.len()) };
    out.copy_from_slice(result);
    for y in out.chunks_exact_mut(hd) {
        unrotate(y);
    }
    if let Some(gate) = gate {
        for (y, &g) in out.iter_mut().zip(gate) {
            *y /= 1.0 + (-g).exp();
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::riir::attn::kv_quant::{KvFormat, quantize_row, sdpa_cpu_quant_pool};
    use crate::riir::variants::VARIANT;
    use metal::MTLResourceOptions;
    use std::time::{Duration, Instant};

    fn run_and_time(mut run: impl FnMut()) -> Duration {
        run();
        let mut times: [Duration; 7] = std::array::from_fn(|_| {
            let start = Instant::now();
            run();
            start.elapsed()
        });
        times.sort_unstable();
        times[3]
    }

    #[test]
    fn packed_gpu_matches_quantized_cpu_across_tile_boundaries() {
        let variant = VARIANT;
        if variant.head_dim != 256 {
            return;
        }
        let mut metal = MetalContext::new().expect("Metal device");
        let dev = metal.device().to_owned();
        let alloc = |bytes| dev.new_buffer(bytes, MTLResourceOptions::StorageModeShared);
        let heads = variant.num_attn_heads;
        let dim = variant.head_dim;
        let qdim = dim * heads;
        let width = dim * variant.num_kv_heads;
        let stride = KvFormat::Turbo4.row_bytes(&variant);
        let mut seed = 41_u32;
        let mut rand = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as f64 / u32::MAX as f64 * 2.0 - 1.0) as f32
        };
        let q: Vec<_> = (0..qdim).map(|_| rand()).collect();
        let gate: Vec<_> = (0..qdim).map(|_| rand()).collect();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        for n in [64_usize, 65, 512, 1024, 1093, 4096] {
            let mut rows = || {
                let mut data = vec![0_u8; n * stride];
                for row in data.chunks_exact_mut(stride) {
                    let input: Vec<_> = (0..width).map(|_| rand()).collect();
                    quantize_row(KvFormat::Turbo4, &variant, &input, row);
                }
                data
            };
            let (k, v) = (rows(), rows());
            let upload = |x: &[u8]| {
                dev.new_buffer_with_data(
                    x.as_ptr().cast(),
                    x.len() as u64,
                    MTLResourceOptions::StorageModeShared,
                )
            };
            let (kb, vb) = (upload(&k), upload(&v));
            let (qb, ob) = (alloc(qdim as u64 * 4), alloc(qdim as u64 * 4));
            let scratch = alloc((n.div_ceil(ROWS) * heads * (dim + 2) * 4) as u64);
            let mut reference = vec![0_f32; qdim];
            let cpu_time = run_and_time(|| sdpa_cpu_quant_pool(
                Some(&pool),
                &variant,
                KvFormat::Turbo4,
                n,
                &q,
                Some(&gate),
                &k,
                &v,
                &mut reference,
            ));
            let mut actual = vec![0_f32; qdim];
            let gpu_time = run_and_time(|| assert!(
                attend(
                    &mut metal,
                    &variant,
                    n,
                    &q,
                    Some(&gate),
                    &kb,
                    &vb,
                    &qb,
                    &scratch,
                    &ob,
                    &mut actual
                )
                .unwrap()
            ));
            eprintln!("Turbo4, {n} rows, median of seven: CPU {cpu_time:?}, Metal {gpu_time:?}");
            for (i, (x, y)) in actual.iter().zip(&reference).enumerate() {
                assert!((x - y).abs() < 3e-5, "len={n} coordinate={i}: {x} vs {y}");
            }
        }
    }
}

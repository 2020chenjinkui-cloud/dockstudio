//! Bit-packed Tanimoto MaxMin diversity sampling & kernel matrix using hardware POPCNT (`u64::count_ones`).

/// Pack an `n_rows x n_bits` byte matrix (`!= 0` means bit set) into contiguous `u64` words.
#[inline]
pub fn pack_bits(bits: &[u8], n_rows: usize, n_bits: usize) -> (Vec<u64>, Vec<u32>, usize) {
    let words = n_bits.div_ceil(64);
    let mut packed = vec![0u64; n_rows * words];
    let mut counts = vec![0u32; n_rows];

    for r in 0..n_rows {
        let row_src = &bits[r * n_bits..(r + 1) * n_bits];
        let row_dst = &mut packed[r * words..(r + 1) * words];
        let mut cnt = 0u32;
        for (b_idx, &val) in row_src.iter().enumerate() {
            if val != 0 {
                row_dst[b_idx >> 6] |= 1u64 << (b_idx & 63);
                cnt += 1;
            }
        }
        counts[r] = cnt;
    }
    (packed, counts, words)
}

#[inline]
fn popcount_dot(a: &[u64], b: &[u64]) -> u32 {
    let mut total = 0u32;
    for (&wa, &wb) in a.iter().zip(b.iter()) {
        total += (wa & wb).count_ones();
    }
    total
}

/// Deterministic greedy MaxMin Tanimoto selection matching `active_learning.py:maxmin_diversity_select`.
pub fn maxmin_tanimoto_select(
    bits: &[u8],
    n_rows: usize,
    n_bits: usize,
    k: usize,
    first_idx: usize,
) -> Vec<i32> {
    if k == 0 || n_rows == 0 {
        return Vec::new();
    }
    if k >= n_rows {
        return (0..n_rows as i32).collect();
    }

    let (packed, counts, words) = pack_bits(bits, n_rows, n_bits);
    let first = first_idx.min(n_rows - 1);
    let mut selected = Vec::with_capacity(k);
    selected.push(first as i32);

    let mut min_dist = vec![2.0f32; n_rows];
    min_dist[first] = -1.0f32;
    let mut chosen = vec![false; n_rows];
    chosen[first] = true;

    for _ in 1..k {
        let last = *selected.last().unwrap() as usize;
        let last_vec = &packed[last * words..(last + 1) * words];
        let last_cnt = counts[last] as f32;

        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;

        for i in 0..n_rows {
            if chosen[i] {
                min_dist[i] = -1.0f32;
            } else {
                let row_vec = &packed[i * words..(i + 1) * words];
                let dot = popcount_dot(row_vec, last_vec) as f32;
                let denom = counts[i] as f32 + last_cnt - dot;
                let sim = if denom > 0.0f32 {
                    dot / denom.max(1e-8f32)
                } else {
                    0.0f32
                };
                let dist = 1.0f32 - sim;
                if dist < min_dist[i] {
                    min_dist[i] = dist;
                }
            }
            if min_dist[i] > best_val {
                best_val = min_dist[i];
                best_idx = i;
            }
        }
        selected.push(best_idx as i32);
        chosen[best_idx] = true;
        min_dist[best_idx] = -1.0f32;
    }

    selected
}

/// Exact `f64` Tanimoto kernel matrix (`n_a x n_b`) matching `TanimotoGPSurrogate._kernel`.
/// When both vectors are all-zero, returns `1.0`.
pub fn tanimoto_kernel_matrix(
    a_bits: &[u8],
    n_a: usize,
    b_bits: &[u8],
    n_b: usize,
    n_bits: usize,
) -> Vec<f64> {
    let (a_packed, a_counts, words) = pack_bits(a_bits, n_a, n_bits);
    let (b_packed, b_counts, _) = pack_bits(b_bits, n_b, n_bits);
    let mut out = vec![0.0f64; n_a * n_b];

    for i in 0..n_a {
        let a_row = &a_packed[i * words..(i + 1) * words];
        let na = a_counts[i] as f64;
        let out_row = &mut out[i * n_b..(i + 1) * n_b];
        for j in 0..n_b {
            let nb = b_counts[j] as f64;
            if na == 0.0 && nb == 0.0 {
                out_row[j] = 1.0;
            } else {
                let b_row = &b_packed[j * words..(j + 1) * words];
                let dot = popcount_dot(a_row, b_row) as f64;
                let denom = na + nb - dot;
                out_row[j] = if denom > 0.0 { dot / denom } else { 0.0 };
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maxmin_and_kernel_basic() {
        // 4 molecules, 8 bits
        let bits: Vec<u8> = vec![
            1, 1, 0, 0, 0, 0, 0, 0, // 0
            1, 1, 0, 0, 0, 0, 0, 0, // 1 (identical to 0)
            0, 0, 1, 1, 0, 0, 0, 0, // 2 (disjoint)
            0, 0, 0, 0, 0, 0, 0, 0, // 3 (zero vec)
        ];
        let sel = maxmin_tanimoto_select(&bits, 4, 8, 3, 0);
        assert_eq!(sel[0], 0);
        assert!(sel.contains(&2));
        let k = tanimoto_kernel_matrix(&bits, 4, &bits, 4, 8);
        assert!((k[0] - 1.0).abs() < 1e-12);
        assert!((k[1] - 1.0).abs() < 1e-12);
        assert!((k[2] - 0.0).abs() < 1e-12);
        assert!((k[3 * 4 + 3] - 1.0).abs() < 1e-12); // both_zero -> 1.0
    }
}

//! Exact Needleman-Wunsch global sequence alignment matching `dockstudio.analysis.pockets._nw_align`.

/// Align `seq_a` and `seq_b` globally (match=2, mismatch=-1, gap=-2).
/// Returns aligned `(idx_a, idx_b)` index pairs in ascending order.
pub fn nw_align(seq_a: &[u8], seq_b: &[u8]) -> Vec<(i32, i32)> {
    let n = seq_a.len();
    let m = seq_b.len();
    if n == 0 || m == 0 {
        return Vec::new();
    }

    const MATCH: i32 = 2;
    const MISMATCH: i32 = -1;
    const GAP: i32 = -2;

    let stride = m + 1;
    let mut dp = vec![0i32; (n + 1) * stride];

    for i in 0..=n {
        dp[i * stride] = (i as i32) * GAP;
    }
    for j in 0..=m {
        dp[j] = (j as i32) * GAP;
    }

    for i in 1..=n {
        let ca = seq_a[i - 1];
        let prev_row = (i - 1) * stride;
        let cur_row = i * stride;
        for j in 1..=m {
            let diag = dp[prev_row + j - 1] + if ca == seq_b[j - 1] { MATCH } else { MISMATCH };
            let up = dp[prev_row + j] + GAP;
            let left = dp[cur_row + j - 1] + GAP;
            dp[cur_row + j] = if diag >= up && diag >= left {
                diag
            } else {
                up.max(left)
            };
        }
    }

    let mut pairs = Vec::with_capacity(n.min(m));
    let mut i = n;
    let mut j = m;
    while i > 0 && j > 0 {
        let score = if seq_a[i - 1] == seq_b[j - 1] {
            MATCH
        } else {
            MISMATCH
        };
        let cur = dp[i * stride + j];
        if cur == dp[(i - 1) * stride + (j - 1)] + score {
            pairs.push(((i - 1) as i32, (j - 1) as i32));
            i -= 1;
            j -= 1;
        } else if cur == dp[(i - 1) * stride + j] + GAP {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    pairs.reverse();
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_identity_and_gap() {
        assert_eq!(nw_align(b"ACDE", b"ACDE"), vec![(0, 0), (1, 1), (2, 2), (3, 3)]);
        assert_eq!(nw_align(b"ACDE", b"ACE"), vec![(0, 0), (1, 1), (3, 2)]);
        assert!(nw_align(b"", b"ABC").is_empty());
    }
}

//! 3D spatial hash grid for exact sphere neighbor counting (`cKDTree.query_ball_point(..., return_length=True)`).

use std::collections::HashMap;

#[inline]
fn cell_coord(val: f64, inv_r: f64) -> i32 {
    (val * inv_r).floor() as i32
}

/// For each query point in `queries` (`n_queries x 3`), count how many atoms in `atoms`
/// (`n_atoms x 3`) satisfy `||atom - query||_2 <= radius`.
pub fn voxel_burial_counts(atoms: &[f64], queries: &[f64], radius: f64) -> Vec<u32> {
    let n_atoms = atoms.len() / 3;
    let n_queries = queries.len() / 3;
    if n_queries == 0 {
        return Vec::new();
    }
    if n_atoms == 0 || radius < 0.0 || !radius.is_finite() {
        return vec![0u32; n_queries];
    }

    let r2 = radius * radius;
    let cell_size = if radius > 0.0 { radius } else { 1.0 };
    let inv_r = 1.0 / cell_size;

    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(n_atoms / 2 + 1);
    for i in 0..n_atoms {
        let base = i * 3;
        let key = (
            cell_coord(atoms[base], inv_r),
            cell_coord(atoms[base + 1], inv_r),
            cell_coord(atoms[base + 2], inv_r),
        );
        grid.entry(key).or_default().push(i);
    }

    let mut out = vec![0u32; n_queries];
    for (q_idx, slot) in out.iter_mut().enumerate() {
        let qb = q_idx * 3;
        let qx = queries[qb];
        let qy = queries[qb + 1];
        let qz = queries[qb + 2];
        let cx = cell_coord(qx, inv_r);
        let cy = cell_coord(qy, inv_r);
        let cz = cell_coord(qz, inv_r);

        let mut count = 0u32;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &a_idx in bucket {
                            let ab = a_idx * 3;
                            let ddx = atoms[ab] - qx;
                            let ddy = atoms[ab + 1] - qy;
                            let ddz = atoms[ab + 2] - qz;
                            if ddx * ddx + ddy * ddy + ddz * ddz <= r2 {
                                count += 1;
                            }
                        }
                    }
                }
            }
        }
        *slot = count;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_sphere_count() {
        let atoms = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 10.0, 0.0, 0.0];
        let queries = vec![0.5, 0.0, 0.0, 10.0, 0.5, 0.0, -50.0, 0.0, 0.0];
        let counts = voxel_burial_counts(&atoms, &queries, 1.0);
        assert_eq!(counts, vec![2, 1, 0]);
    }
}

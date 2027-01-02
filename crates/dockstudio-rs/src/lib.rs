//! DockStudio zero-dependency Rust accelerator library (C ABI + rlib).

pub mod nw;
pub mod sha256;
pub mod tanimoto;
pub mod voxel;

use std::ffi::CStr;
use std::os::raw::{c_char, c_int};
use std::path::Path;
use std::slice;

static VERSION_CSTR: &[u8] = b"2.3.0\0";

#[no_mangle]
pub extern "C" fn ds_version() -> *const c_char {
    VERSION_CSTR.as_ptr() as *const c_char
}

/// Needleman-Wunsch global alignment.
/// Writes aligned `(i, j)` pairs into `out_i[..pairs]` and `out_j[..pairs]`.
/// Returns number of pairs, or `-1` on invalid arguments / insufficient buffer.
#[no_mangle]
pub unsafe extern "C" fn ds_nw_align(
    seq_a: *const u8,
    len_a: usize,
    seq_b: *const u8,
    len_b: usize,
    out_i: *mut i32,
    out_j: *mut i32,
    out_cap: usize,
) -> c_int {
    if (len_a > 0 && seq_a.is_null()) || (len_b > 0 && seq_b.is_null()) {
        return -1;
    }
    let a = if len_a == 0 {
        &[]
    } else {
        slice::from_raw_parts(seq_a, len_a)
    };
    let b = if len_b == 0 {
        &[]
    } else {
        slice::from_raw_parts(seq_b, len_b)
    };
    let pairs = nw::nw_align(a, b);
    if pairs.len() > out_cap {
        return -1;
    }
    if !pairs.is_empty() && (out_i.is_null() || out_j.is_null()) {
        return -1;
    }
    let oi = if pairs.is_empty() {
        &mut []
    } else {
        slice::from_raw_parts_mut(out_i, pairs.len())
    };
    let oj = if pairs.is_empty() {
        &mut []
    } else {
        slice::from_raw_parts_mut(out_j, pairs.len())
    };
    for (idx, &(ia, ib)) in pairs.iter().enumerate() {
        oi[idx] = ia;
        oj[idx] = ib;
    }
    pairs.len() as c_int
}

/// Greedy MaxMin Tanimoto selection. Writes selected indices into `out_indices[..k]`.
/// Returns count written, or `-1` on error.
#[no_mangle]
pub unsafe extern "C" fn ds_maxmin_tanimoto(
    bits: *const u8,
    n_rows: usize,
    n_bits: usize,
    k: usize,
    first_idx: usize,
    out_indices: *mut i32,
    out_cap: usize,
) -> c_int {
    if k == 0 || n_rows == 0 {
        return 0;
    }
    if bits.is_null() || out_indices.is_null() {
        return -1;
    }
    let expected = k.min(n_rows);
    if out_cap < expected {
        return -1;
    }
    let total = match n_rows.checked_mul(n_bits) {
        Some(v) => v,
        None => return -1,
    };
    let mat = slice::from_raw_parts(bits, total);
    let sel = tanimoto::maxmin_tanimoto_select(mat, n_rows, n_bits, expected, first_idx);
    let dst = slice::from_raw_parts_mut(out_indices, sel.len());
    dst.copy_from_slice(&sel);
    sel.len() as c_int
}

/// Exact `f64` Tanimoto kernel matrix (`n_a x n_b`). Returns `0` on success, `-1` on error.
#[no_mangle]
pub unsafe extern "C" fn ds_tanimoto_kernel(
    a_bits: *const u8,
    n_a: usize,
    b_bits: *const u8,
    n_b: usize,
    n_bits: usize,
    out_kernel: *mut f64,
) -> c_int {
    if n_a == 0 || n_b == 0 {
        return 0;
    }
    if a_bits.is_null() || b_bits.is_null() || out_kernel.is_null() {
        return -1;
    }
    let a_len = match n_a.checked_mul(n_bits) {
        Some(v) => v,
        None => return -1,
    };
    let b_len = match n_b.checked_mul(n_bits) {
        Some(v) => v,
        None => return -1,
    };
    let o_len = match n_a.checked_mul(n_b) {
        Some(v) => v,
        None => return -1,
    };
    let a_mat = slice::from_raw_parts(a_bits, a_len);
    let b_mat = slice::from_raw_parts(b_bits, b_len);
    let kmat = tanimoto::tanimoto_kernel_matrix(a_mat, n_a, b_mat, n_b, n_bits);
    let dst = slice::from_raw_parts_mut(out_kernel, o_len);
    dst.copy_from_slice(&kmat);
    0
}

/// 3D spatial-hash sphere neighbor counting. Returns `0` on success, `-1` on error.
#[no_mangle]
pub unsafe extern "C" fn ds_voxel_burial_counts(
    atoms_xyz: *const f64,
    n_atoms: usize,
    queries_xyz: *const f64,
    n_queries: usize,
    radius: f64,
    out_counts: *mut u32,
) -> c_int {
    if n_queries == 0 {
        return 0;
    }
    if queries_xyz.is_null() || out_counts.is_null() || (n_atoms > 0 && atoms_xyz.is_null()) {
        return -1;
    }
    let atoms = if n_atoms == 0 {
        &[]
    } else {
        slice::from_raw_parts(atoms_xyz, n_atoms * 3)
    };
    let queries = slice::from_raw_parts(queries_xyz, n_queries * 3);
    let counts = voxel::voxel_burial_counts(atoms, queries, radius);
    let dst = slice::from_raw_parts_mut(out_counts, n_queries);
    dst.copy_from_slice(&counts);
    0
}

/// Streaming SHA-256 of a file path (UTF-8 C string).
/// Writes 64 hex bytes + NUL terminator into `out_hex` (requires `out_cap >= 65`).
#[no_mangle]
pub unsafe extern "C" fn ds_sha256_file(
    path_cstr: *const c_char,
    out_hex: *mut u8,
    out_cap: usize,
) -> c_int {
    if path_cstr.is_null() || out_hex.is_null() || out_cap < 65 {
        return -1;
    }
    let path_str = match CStr::from_ptr(path_cstr).to_str() {
        Ok(s) => s,
        Err(_) => return -1,
    };
    match sha256::sha256_file(Path::new(path_str)) {
        Ok(hex) => {
            let bytes = hex.as_bytes();
            let dst = slice::from_raw_parts_mut(out_hex, 65);
            dst[..64].copy_from_slice(bytes);
            dst[64] = 0;
            0
        }
        Err(_) => -1,
    }
}

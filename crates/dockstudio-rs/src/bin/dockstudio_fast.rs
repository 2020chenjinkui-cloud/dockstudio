//! Standalone fast CLI utility for DockStudio (`dockstudio-fast`).

use dockstudio_rs::{nw, sha256, tanimoto, voxel};
use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

fn print_usage() {
    eprintln!(
        "dockstudio-fast 2.3.0\n\
         Usage:\n\
           dockstudio-fast sha256 <file>...\n\
           dockstudio-fast verify-audit <job_dir_or_inputs_sha256_json>\n\
           dockstudio-fast bench [--n 2000] [--bits 2048] [--k 50]"
    );
}

fn parse_simple_json_map(text: &str) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim().trim_end_matches(',');
        if let Some((k_raw, v_raw)) = trimmed.split_once(':') {
            let k = k_raw.trim().trim_matches('"');
            let v = v_raw.trim().trim_matches('"');
            if !k.is_empty() && v.len() == 64 && v.bytes().all(|b| b.is_ascii_hexdigit()) {
                pairs.push((k.to_string(), v.to_lowercase()));
            }
        }
    }
    pairs
}

fn cmd_sha256(args: &[String]) -> i32 {
    if args.is_empty() {
        eprintln!("sha256 requires at least one file path");
        return 2;
    }
    let mut rc = 0;
    for path_s in args {
        match sha256::sha256_file(Path::new(path_s)) {
            Ok(hex) => println!("{hex}  {path_s}"),
            Err(err) => {
                eprintln!("error: {path_s}: {err}");
                rc = 1;
            }
        }
    }
    rc
}

fn cmd_verify_audit(args: &[String]) -> i32 {
    if args.is_empty() {
        eprintln!("verify-audit requires a directory or inputs.sha256.json path");
        return 2;
    }
    let input = Path::new(&args[0]);
    let manifest_path = if input.is_dir() {
        input.join("inputs.sha256.json")
    } else {
        input.to_path_buf()
    };
    let text = match fs::read_to_string(&manifest_path) {
        Ok(t) => t,
        Err(err) => {
            println!(
                "{{\"ok\":false,\"error\":\"cannot read {}: {}\"}}",
                manifest_path.display(),
                err
            );
            return 1;
        }
    };
    let entries = parse_simple_json_map(&text);
    let base_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let mut checked = 0usize;
    let mut matched = 0usize;
    let mut skipped = 0usize;
    for (key, expected) in entries {
        let candidate = base_dir.join(&key);
        if candidate.is_file() {
            checked += 1;
            if let Ok(actual) = sha256::sha256_file(&candidate) {
                if actual == expected {
                    matched += 1;
                }
            }
        } else {
            skipped += 1;
        }
    }
    let ok = checked == matched;
    println!(
        "{{\"ok\":{ok},\"manifest\":\"{}\",\"checked\":{checked},\"matched\":{matched},\"skipped\":{skipped}}}",
        manifest_path.display()
    );
    if ok {
        0
    } else {
        1
    }
}

fn cmd_bench(args: &[String]) -> i32 {
    let mut n = 2000usize;
    let mut bits = 2048usize;
    let mut k = 50usize;
    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--n" if idx + 1 < args.len() => {
                n = args[idx + 1].parse().unwrap_or(n);
                idx += 2;
            }
            "--bits" if idx + 1 < args.len() => {
                bits = args[idx + 1].parse().unwrap_or(bits);
                idx += 2;
            }
            "--k" if idx + 1 < args.len() => {
                k = args[idx + 1].parse().unwrap_or(k);
                idx += 2;
            }
            _ => idx += 1,
        }
    }

    // Deterministic synthetic dataset (xorshift64)
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut mat = vec![0u8; n * bits];
    for val in &mut mat {
        *val = if (next_u64() & 0x3f) == 0 { 1 } else { 0 };
    }

    let t0 = Instant::now();
    let sel = tanimoto::maxmin_tanimoto_select(&mat, n, bits, k, 0);
    let maxmin_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let seq_a: Vec<u8> = (0..500).map(|i| b"ACDEFGHIKLMNPQRSTVWY"[i % 20]).collect();
    let seq_b: Vec<u8> = (0..500)
        .map(|i| b"ACDEFGHIKLMNPQRSTVWY"[(i + (i / 17)) % 20])
        .collect();
    let t1 = Instant::now();
    let pairs = nw::nw_align(&seq_a, &seq_b);
    let nw_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let atoms: Vec<f64> = (0..1500 * 3)
        .map(|i| ((i as f64) * 0.137).sin() * 20.0)
        .collect();
    let queries: Vec<f64> = (0..10000 * 3)
        .map(|i| ((i as f64) * 0.271).cos() * 22.0)
        .collect();
    let t2 = Instant::now();
    let counts = voxel::voxel_burial_counts(&atoms, &queries, 8.0);
    let voxel_ms = t2.elapsed().as_secs_f64() * 1000.0;

    let sha_buf = vec![b'A'; 1024 * 1024];
    let t3 = Instant::now();
    let digest = sha256::sha256_bytes(&sha_buf);
    let sha_ms = t3.elapsed().as_secs_f64() * 1000.0;

    println!(
        "{{\"ok\":true,\"n\":{n},\"bits\":{bits},\"k\":{k},\"selected\":{},\"maxmin_ms\":{maxmin_ms:.3},\"nw_pairs\":{},\"nw_ms\":{nw_ms:.3},\"voxel_sum\":{},\"voxel_ms\":{voxel_ms:.3},\"sha256_1mb_ms\":{sha_ms:.3},\"digest_prefix\":\"{}\"}}",
        sel.len(),
        pairs.len(),
        counts.iter().map(|&v| v as u64).sum::<u64>(),
        &digest[..12]
    );
    0
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        std::process::exit(2);
    }
    let code = match args[0].as_str() {
        "sha256" => cmd_sha256(&args[1..]),
        "verify-audit" => cmd_verify_audit(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "-h" | "--help" | "help" => {
            print_usage();
            0
        }
        other => {
            eprintln!("Unknown subcommand: {other}");
            print_usage();
            2
        }
    };
    std::process::exit(code);
}

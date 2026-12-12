use anyhow::{Context, Result};
use flate2::read::GzDecoder;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Cached local paths for both heterogeneous open-source models + ONNX Runtime dynamic library.
#[derive(Debug, Clone)]
pub struct ModelWeightPaths {
    pub trocr_safetensors: PathBuf,
    pub trocr_tokenizer: PathBuf,
    pub ppocr_rec_onnx: PathBuf,
    pub ppocr_dict_txt: PathBuf,
    pub ort_dylib: PathBuf,
}

const TROCR_WEIGHTS_URL: &str =
    "https://huggingface.co/microsoft/trocr-small-printed/resolve/main/model.safetensors";
const TROCR_TOKENIZER_URL: &str =
    "https://huggingface.co/Xenova/trocr-small-printed/resolve/main/tokenizer.json";
const PPOCR_REC_URL: &str =
    "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/rec.onnx";
const PPOCR_DICT_URL: &str =
    "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/dict.txt";
const ORT_LINUX_TGZ_URL: &str =
    "https://github.com/microsoft/onnxruntime/releases/download/v1.20.1/onnxruntime-linux-x64-1.20.1.tgz";

/// Resolve the default model cache directory (`/tmp/forensic-pdf-models` or `FORENSIC_PDF_MODELS_DIR`).
pub fn default_cache_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("FORENSIC_PDF_MODELS_DIR") {
        return PathBuf::from(env_dir);
    }
    PathBuf::from("/tmp/forensic-pdf-models")
}

/// Download a file via pure-Rust `ureq` if not already cached locally (atomic temp write).
fn ensure_file(url: &str, dest: &Path, min_bytes: u64) -> Result<()> {
    if let Ok(meta) = fs::metadata(dest) {
        if meta.len() >= min_bytes {
            return Ok(());
        }
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }

    eprintln!("[forensic-pdf] Downloading: {} -> {}", url, dest.display());
    let agent = ureq::Agent::new_with_defaults();
    let mut resp = agent
        .get(url)
        .header("User-Agent", "forensic-pdf/0.1")
        .call()
        .with_context(|| format!("HTTP GET failed for {}", url))?;

    let tmp_path = dest.with_extension("part");
    let mut file = fs::File::create(&tmp_path)?;
    let mut reader = resp.body_mut().as_reader();
    let mut buf = vec![0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        std::io::Write::write_all(&mut file, &buf[..n])?;
        total += n as u64;
    }
    drop(file);

    if total < min_bytes {
        let _ = fs::remove_file(&tmp_path);
        anyhow::bail!(
            "Downloaded file {} too small ({} bytes < expected {} bytes)",
            dest.display(),
            total,
            min_bytes
        );
    }
    fs::rename(&tmp_path, dest)?;
    eprintln!(
        "[forensic-pdf] Cached {} ({:.2} MB)",
        dest.display(),
        total as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

/// Pure-Rust minimal tar.gz extractor to pull `libonnxruntime.so.1.20.1` without any external CLI.
fn ensure_ort_dylib(cache_dir: &Path) -> Result<PathBuf> {
    let target = cache_dir.join("ort/lib/libonnxruntime.so.1.20.1");
    if let Ok(meta) = fs::metadata(&target) {
        if meta.len() > 5_000_000 {
            return Ok(target);
        }
    }
    let tgz_path = cache_dir.join("ort/onnxruntime-linux-x64-1.20.1.tgz");
    ensure_file(ORT_LINUX_TGZ_URL, &tgz_path, 5_000_000)?;

    let file = fs::File::open(&tgz_path)?;
    let mut gz = GzDecoder::new(file);
    let mut header = [0u8; 512];
    loop {
        if gz.read_exact(&mut header).is_err() {
            break;
        }
        if header.iter().all(|&b| b == 0) {
            break;
        }
        let name_end = header[..100].iter().position(|&b| b == 0).unwrap_or(100);
        let name = String::from_utf8_lossy(&header[..name_end]).to_string();
        let size_str = String::from_utf8_lossy(&header[124..136])
            .trim_matches(|c: char| c == '\0' || c == ' ')
            .to_string();
        let size = u64::from_str_radix(&size_str, 8).unwrap_or(0);
        let padded = ((size + 511) / 512) * 512;

        if name.ends_with("libonnxruntime.so.1.20.1") && size > 5_000_000 {
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            let mut data = vec![0u8; size as usize];
            gz.read_exact(&mut data)?;
            fs::write(&target, &data)?;
            return Ok(target);
        } else {
            let mut rem = padded;
            let mut skip = [0u8; 4096];
            while rem > 0 {
                let n = rem.min(skip.len() as u64) as usize;
                gz.read_exact(&mut skip[..n])?;
                rem -= n as u64;
            }
        }
    }
    anyhow::bail!("libonnxruntime.so.1.20.1 not found inside downloaded archive")
}

/// Ensure all required weights & runtime libraries for both heterogeneous models are cached locally.
pub fn ensure_all_weights(cache_dir: &Path) -> Result<ModelWeightPaths> {
    let trocr_dir = cache_dir.join("trocr-small-printed");
    let ppocr_dir = cache_dir.join("ppocrv5-en");

    let paths = ModelWeightPaths {
        trocr_safetensors: trocr_dir.join("model.safetensors"),
        trocr_tokenizer: trocr_dir.join("tokenizer.json"),
        ppocr_rec_onnx: ppocr_dir.join("rec.onnx"),
        ppocr_dict_txt: ppocr_dir.join("dict.txt"),
        ort_dylib: ensure_ort_dylib(cache_dir)?,
    };

    ensure_file(TROCR_WEIGHTS_URL, &paths.trocr_safetensors, 200_000_000)?;
    ensure_file(TROCR_TOKENIZER_URL, &paths.trocr_tokenizer, 500_000)?;
    ensure_file(PPOCR_REC_URL, &paths.ppocr_rec_onnx, 5_000_000)?;
    ensure_file(PPOCR_DICT_URL, &paths.ppocr_dict_txt, 50)?;

    Ok(paths)
}

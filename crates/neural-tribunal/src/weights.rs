//! Pinned CPU runtime and weights. Only explicit setup may access the network.
use anyhow::{bail, ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tempfile::NamedTempFile;

#[derive(Debug, Clone)]
pub struct ModelWeightPaths {
    pub trocr_safetensors: PathBuf,
    pub trocr_tokenizer: PathBuf,
    pub ppocr_rec_onnx: PathBuf,
    pub ppocr_dict_txt: PathBuf,
    pub ort_dylib: PathBuf,
}

pub fn default_cache_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("FORENSIC_PDF_MODELS_DIR").filter(|d| !d.is_empty()) {
        return dir.into();
    }
    std::env::var_os(if cfg!(windows) {
        "LOCALAPPDATA"
    } else {
        "HOME"
    })
    .map(PathBuf::from)
    .map(|d| if cfg!(windows) { d } else { d.join(".cache") })
    .unwrap_or_else(|| PathBuf::from("."))
    .join("forensic-pdf/models")
}

struct Asset {
    name: &'static str,
    url: &'static str,
    sha: &'static str,
    bytes: u64,
}

const DET: Asset = Asset {
    name: "ppocrv6-small/det.onnx",
    url: "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx/resolve/28fe5895c24fd108c19eb3e8479f4ab385fbfc62/inference.onnx",
    sha: "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e",
    bytes: 9880512,
};
const REC: Asset = Asset {
    name: "ppocrv6-small/rec.onnx",
    url: "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/b8f84f0b80c529de40b4fbb3544b84fa7233a513/inference.onnx",
    sha: "5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634",
    bytes: 21159378,
};
const DICT: Asset = Asset {
    name: "ppocrv6-small/rec.yml",
    url: "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/b8f84f0b80c529de40b4fbb3544b84fa7233a513/inference.yml",
    sha: "ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1",
    bytes: 150579,
};
const TINY: [Asset; 3] = [
    Asset {
        name: "ppocrv6-tiny/det.onnx",
        url: "https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx/resolve/2ba1506c0380b8f0b03dd142459aac66d4421f6c/inference.onnx",
        sha: "193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8",
        bytes: 1780590,
    },
    Asset {
        name: "ppocrv6-tiny/rec.onnx",
        url: "https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx/resolve/2612ab37152ae0a677521bae4e1e3d4fb4cf7c30/inference.onnx",
        sha: "9ef676d6ed3c88256a2d92c640c44f25b0c40947e111b14b8be8f594091563e6",
        bytes: 4462639,
    },
    Asset {
        name: "ppocrv6-tiny/rec.yml",
        url: "https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx/resolve/2612ab37152ae0a677521bae4e1e3d4fb4cf7c30/inference.yml",
        sha: "66170210bad538e83fff3c4a3867e547d6bf20b50d64b20347c4b913f3034ea1",
        bytes: 55571,
    },
];

fn assets(tiny: bool) -> &'static [Asset; 3] {
    if tiny {
        &TINY
    } else {
        &[DET, REC, DICT]
    }
}

const FORMULA: [Asset; 3] = [
    Asset {
        name: "pix2text-mfr-1.5/encoder_model.onnx",
        url: "https://huggingface.co/breezedeus/pix2text-mfr-1.5/resolve/1cef9f0bdcd6a4c63df7de1311fb0894593340cc/encoder_model.onnx",
        sha: "080a3f660f08bc9ebcacdd96e34be6b6400f8c7e62d7cd0dd8251badc37f610b",
        bytes: 87_510_770,
    },
    Asset {
        name: "pix2text-mfr-1.5/decoder_model.onnx",
        url: "https://huggingface.co/breezedeus/pix2text-mfr-1.5/resolve/1cef9f0bdcd6a4c63df7de1311fb0894593340cc/decoder_model.onnx",
        sha: "917deb98e91a0453c5f234f58a0f32f9fb037de8527c7eb4ed394daf9e692f2a",
        bytes: 32_026_253,
    },
    Asset {
        name: "pix2text-mfr-1.5/tokenizer.json",
        url: "https://huggingface.co/breezedeus/pix2text-mfr-1.5/resolve/1cef9f0bdcd6a4c63df7de1311fb0894593340cc/tokenizer.json",
        sha: "4ffbeb2143e6a38324bb6111b7a8109530d38a076a8439aa5777535f0a32758a",
        bytes: 113_168,
    },
];

const LEGACY: [Asset; 4] = [
    Asset {
        name: "trocr-small-printed/model.safetensors",
        url: "https://huggingface.co/microsoft/trocr-small-printed/resolve/04e994ab854b0089d4929f48c2b4dbe2ce78a340/model.safetensors",
        sha: "49350a39968df83e5a1adc90fc0ede02ff247671aed70b842af350fd4a7103f3",
        bytes: 245839136,
    },
    Asset {
        name: "trocr-small-printed/tokenizer.json",
        url: "https://huggingface.co/Xenova/trocr-small-printed/resolve/56c1626ea0b4aab378f3228235be2e824d4256bd/tokenizer.json",
        sha: "68bcb5468c854362a615f3d2ff6a5e4091a85f4c8198993ed9a30afe0b143737",
        bytes: 4494727,
    },
    Asset {
        name: "ppocrv5-en/rec.onnx",
        url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/english/rec.onnx",
        sha: "4e16deb22c4da6468bdca539b2cd3c8687825538b67109177c47d359ab994cd7",
        bytes: 7830888,
    },
    Asset {
        name: "ppocrv5-en/dict.txt",
        url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/english/dict.txt",
        sha: "e025a66d31f327ba0c232e03f407ae8d105e1e709e7ccb3f408aa778c24e70d6",
        bytes: 1416,
    },
];

// Wheels are signed-off here by digest and treated as ZIP containers only.
// Extract exactly the named native library. No Python installation or execution.
struct Runtime {
    archive: Asset,
    member: &'static str,
    sha: &'static str,
}

fn runtime() -> Result<Runtime> {
    if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        Ok(Runtime {
            archive: Asset {
                name: "ort-1.31.0/onnxruntime.dll",
                url: "https://files.pythonhosted.org/packages/be/ed/b12cea136ccd7b03d924f46b8393faf7ceac21115c0c50e729faa248cf23/onnxruntime-1.31.0-cp312-cp312-win_amd64.whl",
                sha: "09d56445c1753e66e0912de69d3f0184016ad9a191dcd6925bf5dd570d2bfbe5",
                bytes: 14888841,
            },
            member: "onnxruntime/capi/onnxruntime.dll",
            sha: "aa7737cc5c987286f09f6f12304fa786ea697b11b4ca7ab59a027ff4ce343a9c",
        })
    } else if cfg!(all(
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    )) {
        Ok(Runtime {
            archive: Asset {
                name: "ort-1.31.0/libonnxruntime.so.1.31.0",
                url: "https://files.pythonhosted.org/packages/6c/44/1e9e762b95b7da0a8424913a1ed7c38cdaf88624a3c41ddba24ebac88bc9/onnxruntime-1.31.0-cp312-cp312-manylinux_2_28_x86_64.whl",
                sha: "5e129d6c56abd53e659cb70f00a108d6824086470ff99c2e47a82e5786563db3",
                bytes: 23760984,
            },
            member: "onnxruntime/capi/libonnxruntime.so.1.31.0",
            sha: "21901b1b02233484b80888c16f4f5473742f796bf5528d5d0c4073dbe9802001",
        })
    } else {
        bail!("packaged ONNX Runtime requires x86_64 Windows or GNU/Linux")
    }
}

fn verify(path: &Path, expected: &str) -> Result<()> {
    let mut file = File::open(path).with_context(|| format!("missing {}", path.display()))?;
    ensure!(file.metadata()?.is_file(), "not a file: {}", path.display());
    let mut hash = Sha256::new();
    io::copy(&mut file, &mut hash)?;
    ensure!(
        hex::encode(hash.finalize()) == expected,
        "SHA-256 mismatch: {}",
        path.display()
    );
    Ok(())
}

fn install(root: &Path, asset: &Asset, extracted: Option<(&str, &str)>) -> Result<()> {
    let dest = root.join(asset.name);
    let final_sha = extracted.map_or(asset.sha, |(_, sha)| sha);
    if verify(&dest, final_sha).is_ok() {
        return Ok(());
    }
    let parent = dest.parent().context("missing model directory")?;
    fs::create_dir_all(parent)?;
    eprintln!("Fetching {} ({} bytes)", asset.name, asset.bytes);
    let config = ureq::Agent::config_builder()
        .https_only(true)
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_global(Some(Duration::from_secs(600)))
        .build();
    let mut response = ureq::Agent::new_with_config(config)
        .get(asset.url)
        .call()
        .with_context(|| format!("download failed for {}", asset.name))?;
    let mut tmp = NamedTempFile::new_in(parent)?;
    let n = io::copy(
        &mut response.body_mut().as_reader().take(asset.bytes + 1),
        &mut tmp,
    )?;
    ensure!(
        n == asset.bytes,
        "unexpected length for {}: {n}",
        asset.name
    );
    verify(tmp.path(), asset.sha)?;

    if let Some((member, sha)) = extracted {
        let mut zip = zip::ZipArchive::new(tmp.reopen()?)?;
        let mut lib = NamedTempFile::new_in(parent)?;
        io::copy(&mut zip.by_name(member)?, &mut lib)?;
        verify(lib.path(), sha)?;
        tmp = lib;
    }
    tmp.as_file().sync_all()?;
    tmp.persist(&dest)?;
    Ok(())
}

pub fn setup(root: &Path, tiny: bool, legacy: bool) -> Result<()> {
    setup_with_formula(root, tiny, legacy, false)
}

pub fn setup_with_formula(root: &Path, tiny: bool, legacy: bool, formula: bool) -> Result<()> {
    let rt = runtime()?;
    install(root, &rt.archive, Some((rt.member, rt.sha)))?;
    for asset in assets(tiny) {
        install(root, asset, None)?;
    }
    if formula {
        for asset in &FORMULA {
            install(root, asset, None)?;
        }
    }
    if legacy {
        for asset in &LEGACY {
            install(root, asset, None)?;
        }
    }
    Ok(())
}

fn verified_runtime(root: &Path) -> Result<PathBuf> {
    let rt = runtime()?;
    let path = root.join(rt.archive.name);
    verify(&path, rt.sha).context("run forensic-pdf setup to provision ONNX Runtime")?;
    Ok(path.canonicalize()?)
}

pub(crate) struct OcrPaths {
    pub runtime: PathBuf,
    pub detector: PathBuf,
    pub recognizer: PathBuf,
    pub dictionary: PathBuf,
}

#[derive(Debug, Clone)]
pub struct FormulaPaths {
    pub encoder: PathBuf,
    pub decoder: PathBuf,
    pub tokenizer: PathBuf,
}

/// Returns verified Pix2Text-MFR-1.5 paths if installed in cache (never hits network).
pub fn formula_paths_if_present(root: &Path) -> Option<FormulaPaths> {
    for asset in &FORMULA {
        if verify(&root.join(asset.name), asset.sha).is_err() {
            return None;
        }
    }
    Some(FormulaPaths {
        encoder: root.join(FORMULA[0].name),
        decoder: root.join(FORMULA[1].name),
        tokenizer: root.join(FORMULA[2].name),
    })
}

pub(crate) fn ocr_paths(root: &Path, tiny: bool) -> Result<OcrPaths> {
    let runtime = verified_runtime(root)?;
    let files = assets(tiny);
    for asset in files {
        verify(&root.join(asset.name), asset.sha).context(if tiny {
            "run forensic-pdf setup --tiny"
        } else {
            "run forensic-pdf setup"
        })?;
    }
    Ok(OcrPaths {
        runtime,
        detector: root.join(files[0].name),
        recognizer: root.join(files[1].name),
        dictionary: root.join(files[2].name),
    })
}

pub fn ensure_all_weights(root: &Path) -> Result<ModelWeightPaths> {
    for asset in &LEGACY {
        verify(&root.join(asset.name), asset.sha).context("run forensic-pdf setup --legacy")?;
    }
    Ok(ModelWeightPaths {
        trocr_safetensors: root.join(LEGACY[0].name),
        trocr_tokenizer: root.join(LEGACY[1].name),
        ppocr_rec_onnx: root.join(LEGACY[2].name),
        ppocr_dict_txt: root.join(LEGACY[3].name),
        ort_dylib: verified_runtime(root)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn offline_loading_rejects_corrupt_runtime_before_inference() {
        let dir = tempfile::tempdir().unwrap();
        let Ok(rt) = runtime() else { return };
        let path = dir.path().join(rt.archive.name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, b"corrupt").unwrap();
        assert!(format!("{:#}", verified_runtime(dir.path()).unwrap_err()).contains("SHA-256"));
    }
}

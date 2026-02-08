use std::fs;
use std::io::Write;
use std::path::Path;

const RELEASE_URL: &str = "https://github.com/guilhhotina/dreamy/releases/download/model-v1.0";

// Expected file sizes (bytes)
const MODEL_SIZE: u64 = 253_115_424;
const TOKENIZER_SIZE: u64 = 33_384_570;
const CONFIG_SIZE: u64 = 1_352;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let out_dir = std::env::var("OUT_DIR").unwrap();
    let assets_dir = Path::new(&out_dir).join("assets");
    fs::create_dir_all(&assets_dir).unwrap();

    // Download each file if needed
    download_if_missing(&assets_dir, "model.gguf", MODEL_SIZE);
    download_if_missing(&assets_dir, "tokenizer.json", TOKENIZER_SIZE);
    download_if_missing(&assets_dir, "config.json", CONFIG_SIZE);

    // Set environment variable for the engine to find assets
    println!("cargo:rustc-env=MODEL_ASSETS_DIR={}", assets_dir.display());
}

fn download_if_missing(dir: &Path, filename: &str, expected_size: u64) {
    let path = dir.join(filename);

    // Check if file exists with correct size
    if let Ok(metadata) = fs::metadata(&path) {
        if metadata.len() == expected_size {
            println!("cargo:warning=✓ {} already cached", filename);
            return;
        }
    }

    let url = format!("{}/{}", RELEASE_URL, filename);
    println!("cargo:warning=Downloading {}...", filename);

    // Try to download
    match ureq::get(&url).set("User-Agent", "dreamy-build/1.0").call() {
        Ok(response) => {
            let mut file = fs::File::create(&path).unwrap();
            let mut reader = response.into_reader();
            std::io::copy(&mut reader, &mut file).unwrap();
            file.flush().unwrap();

            let actual_size = fs::metadata(&path).unwrap().len();
            if actual_size == expected_size {
                println!(
                    "cargo:warning= Downloaded {} ({} bytes)",
                    filename, actual_size
                );
            } else {
                println!(
                    "cargo:warning= Size mismatch for {}: expected {}, got {}",
                    filename, expected_size, actual_size
                );
            }
        }
        Err(e) => {
            println!("cargo:warning= Failed to download {}: {}", filename, e);
            // Don't panic - let the build continue and fail at runtime if file is needed
        }
    }
}

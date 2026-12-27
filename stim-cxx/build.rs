use std::{
    env, fs,
    path::{Path, PathBuf, absolute},
    process::Command,
};

fn pinned_commit() -> &'static str {
    include_str!("upstream.toml")
        .lines()
        .find_map(|line| line.strip_prefix("commit = \"")?.strip_suffix('"'))
        .filter(|s| s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .expect("missing or invalid commit in upstream.toml")
}

fn collect_vendor_sources(vendor_dir: &Path) -> Vec<PathBuf> {
    let file_list = vendor_dir.join("file_lists").join("source_files_no_main");
    println!("cargo:rerun-if-changed={}", file_list.display());

    fs::read_to_string(&file_list)
        .expect("failed to read Stim source file list")
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(|line| vendor_dir.join(line))
        .collect()
}

fn watch_tree(dir: &Path, vendor: bool) {
    // The vendor source list tracks additions. A directory-wide watch would also track upstream tests.
    if !vendor {
        println!("cargo:rerun-if-changed={}", dir.display());
    }
    for entry in fs::read_dir(dir).expect("missing Stim source directory") {
        let entry = entry.expect("cannot read Stim source directory");
        let path = entry.path();
        if entry.file_type().expect("cannot stat source file").is_dir() {
            watch_tree(&path, vendor);
            continue;
        }
        if vendor {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.ends_with(".py")
                || [".test.", ".perf.", ".pybind."]
                    .iter()
                    .any(|suffix| name.contains(suffix))
            {
                continue;
            }
        }
        println!("cargo:rerun-if-changed={}", path.display());
    }
}

fn env_is_true(name: &str) -> bool {
    matches!(
        env::var(name).as_deref(),
        Ok("1" | "true" | "TRUE" | "yes" | "YES" | "on" | "ON")
    )
}

struct PrebuiltTarget {
    local_name: &'static str,
    link_name: &'static str,
    extension: &'static str,
    width: &'static str,
}

fn prebuilt_target(target: &str) -> Option<PrebuiltTarget> {
    match target {
        "x86_64-pc-windows-msvc" => {
            // The Windows archive links the dynamic MSVC runtime.
            if env::var("CARGO_CFG_TARGET_FEATURE")
                .is_ok_and(|features| features.split(',').any(|f| f == "crt-static"))
            {
                return None;
            }
            Some(PrebuiltTarget {
                local_name: "libstim.lib",
                link_name: "libstim",
                extension: "lib",
                width: "64",
            })
        }
        "x86_64-unknown-linux-gnu" | "aarch64-unknown-linux-gnu" | "aarch64-apple-darwin" => {
            Some(PrebuiltTarget {
                local_name: "libstim.a",
                link_name: "stim",
                extension: "a",
                width: if target.starts_with("x86_64-") {
                    "128"
                } else {
                    "64"
                },
            })
        }
        _ => None,
    }
}

fn release_asset_name(target: &str, extension: &str) -> String {
    format!("stim-cxx-libstim-{target}.{extension}")
}

fn release_asset_url(target: &str, extension: &str) -> String {
    let base = env::var("STIM_RS_PREBUILT_BASE_URL").unwrap_or_else(|_| {
        let repo = env::var("CARGO_PKG_REPOSITORY")
            .unwrap_or_else(|_| "https://github.com/inmzhang/stim-rs".to_owned())
            .trim_end_matches(".git")
            .to_owned();
        format!("{repo}/releases/download/v{}", env!("CARGO_PKG_VERSION"))
    });
    format!(
        "{}/{}",
        base.trim_end_matches('/'),
        release_asset_name(target, extension)
    )
}

fn expected_sha256(manifest_dir: &Path, asset_name: &str) -> Option<String> {
    let manifest = fs::read_to_string(manifest_dir.join("prebuilt-sha256.txt")).ok()?;
    manifest
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .filter_map(|line| {
            let mut parts = line.split_whitespace();
            Some((parts.next()?, parts.next()?))
        })
        .find_map(|(hash, name)| {
            if name != asset_name {
                return None;
            }
            assert!(
                hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()),
                "invalid SHA-256 entry for {name}"
            );
            Some(hash.to_ascii_lowercase())
        })
}

fn computed_sha256(path: &Path) -> Option<String> {
    let output = if cfg!(windows) {
        Command::new("certutil")
            .arg("-hashfile")
            .arg(path)
            .arg("SHA256")
            .output()
            .ok()?
    } else if cfg!(target_os = "macos") {
        Command::new("shasum")
            .arg("-a")
            .arg("256")
            .arg(path)
            .output()
            .ok()?
    } else {
        Command::new("sha256sum").arg(path).output().ok()?
    };
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let hash = if cfg!(windows) {
        stdout.lines().nth(1)?.trim()
    } else {
        stdout.lines().next()?.split_whitespace().next()?
    };
    (hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| hash.to_ascii_lowercase())
}

fn hash_matches(path: &Path, expected_hash: &str) -> bool {
    computed_sha256(path).as_deref() == Some(expected_hash)
}

fn copy_prebuilt_asset(source: &Path, out_dir: &Path, local_name: &str) -> Option<PathBuf> {
    let cache_dir = out_dir.join("stim-rs-prebuilt");
    fs::create_dir_all(&cache_dir).ok()?;
    fs::copy(source, cache_dir.join(local_name)).ok()?;
    Some(cache_dir)
}

fn find_prebuilt_dir(
    target: &str,
    manifest_dir: &Path,
    out_dir: &Path,
) -> Option<(PathBuf, &'static str, PrebuiltTarget)> {
    if env_is_true("STIM_RS_BUILD_FROM_SOURCE") {
        return None;
    }
    let Some(spec) = prebuilt_target(target) else {
        if env::var_os("STIM_RS_PREBUILT_DIR").is_some() {
            println!(
                "cargo:warning=STIM_RS_PREBUILT_DIR is unsupported for {target} with these target features; building Stim from source"
            );
        }
        return None;
    };
    let PrebuiltTarget {
        local_name,
        extension,
        ..
    } = spec;
    if let Ok(dir) = env::var("STIM_RS_PREBUILT_DIR") {
        let dir = absolute(&dir).expect("invalid STIM_RS_PREBUILT_DIR");
        let local = dir.join(local_name);
        if local.is_file() {
            println!("cargo:rerun-if-changed={}", local.display());
            return Some((dir, "prebuilt-dir", spec));
        }
        let name = release_asset_name(target, extension);
        let asset = dir.join(&name);
        println!("cargo:rerun-if-changed={}", asset.display());
        assert!(
            asset.is_file(),
            "missing Stim library in STIM_RS_PREBUILT_DIR: {name}"
        );
        if let Some(hash) = expected_sha256(manifest_dir, &name) {
            assert!(hash_matches(&asset, &hash), "invalid checksum for {name}");
        }
        let dir = copy_prebuilt_asset(&asset, out_dir, local_name)
            .expect("missing or unreadable Stim library in STIM_RS_PREBUILT_DIR");
        return Some((dir, "prebuilt-dir", spec));
    }

    let cache_dir = out_dir.join("stim-rs-prebuilt");
    let lib_path = cache_dir.join(local_name);
    let asset_name = release_asset_name(target, extension);
    let expected_hash = expected_sha256(manifest_dir, &asset_name)?;
    if lib_path.exists() && hash_matches(&lib_path, &expected_hash) {
        return Some((cache_dir, "prebuilt", spec));
    }
    if env_is_true("CARGO_NET_OFFLINE") {
        return None;
    }

    fs::create_dir_all(&cache_dir).ok()?;
    let url = release_asset_url(target, extension);
    let status = Command::new("curl")
        .arg("-fsSL")
        .arg("--retry")
        .arg("3")
        .arg("--connect-timeout")
        .arg("10")
        .arg("--max-time")
        .arg("120")
        .arg("-o")
        .arg(&lib_path)
        .arg(&url)
        .status();

    match status {
        Ok(status)
            if status.success() && lib_path.exists() && hash_matches(&lib_path, &expected_hash) =>
        {
            Some((cache_dir, "prebuilt", spec))
        }
        _ => {
            let _ = fs::remove_file(&lib_path);
            println!(
                "cargo:warning=failed to download or verify {url}; building bundled Stim source"
            );
            None
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=upstream.toml");
    println!("cargo:rerun-if-changed=prebuilt-sha256.txt");
    println!("cargo:rerun-if-changed=src/lib.rs");
    watch_tree(Path::new("include"), false);
    watch_tree(Path::new("src/ffi"), false);
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    println!("cargo:rerun-if-env-changed=STIM_RS_VENDOR_DIR");
    println!("cargo:rerun-if-env-changed=STIM_RS_BUILD_FROM_SOURCE");
    println!("cargo:rerun-if-env-changed=STIM_RS_PREBUILT_DIR");
    println!("cargo:rerun-if-env-changed=STIM_RS_PREBUILT_BASE_URL");
    println!("cargo:rerun-if-env-changed=CARGO_NET_OFFLINE");

    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("missing CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("missing OUT_DIR"));
    let target = env::var("TARGET").expect("missing TARGET");
    let packaged_vendor_dir = manifest_dir.join("vendor").join("stim");
    let (vendor_dir, vendor_mode) = match env::var("STIM_RS_VENDOR_DIR") {
        Ok(path) => (PathBuf::from(path), "override"),
        Err(_) => (packaged_vendor_dir, "packaged"),
    };
    println!("cargo:rustc-env=STIM_RS_CXX_STANDARD=c++20");
    println!(
        "cargo:rustc-env=STIM_RS_PINNED_STIM_COMMIT={}",
        pinned_commit()
    );
    println!("cargo:rustc-env=STIM_RS_TARGET={target}");
    println!(
        "cargo:rustc-env=STIM_RS_VENDOR_STIM_DIR={}",
        vendor_dir.display()
    );
    if env_is_true("DOCS_RS") {
        println!("cargo:rustc-env=STIM_RS_VENDOR_STIM_MODE=docs");
        return;
    }
    let vendor_src_dir = vendor_dir.join("src");
    if !vendor_src_dir.join("stim.h").is_file() {
        panic!(
            "missing Stim source in {}. Run git submodule update --init --recursive",
            vendor_dir.display()
        );
    }

    watch_tree(&vendor_src_dir, true);
    let prebuilt = if vendor_mode == "packaged" {
        find_prebuilt_dir(&target, &manifest_dir, &out_dir)
    } else {
        None
    };

    println!(
        "cargo:rustc-env=STIM_RS_VENDOR_STIM_MODE={}",
        prebuilt
            .as_ref()
            .map(|(_, mode, _)| *mode)
            .unwrap_or(vendor_mode)
    );

    let mut build = cxx_build::bridge("src/lib.rs");
    if prebuilt.is_none() {
        build.files(collect_vendor_sources(&vendor_dir));
    }
    let mut sources = fs::read_dir("src/ffi")
        .expect("missing bridge sources")
        .map(|file| file.expect("cannot read bridge source").path())
        .filter(|file| file.extension().is_some_and(|ext| ext == "cc"))
        .collect::<Vec<_>>();
    sources.sort();
    build
        .files(sources)
        .std("c++20")
        .warnings(false)
        .include("include")
        .include(&vendor_dir)
        .include(&vendor_src_dir);
    if !build.get_compiler().is_like_msvc() {
        // Stim's SIMD storage is accessed through several different pointer types.
        build.flag_if_supported("-fno-strict-aliasing");
        if prebuilt
            .as_ref()
            .is_some_and(|(_, _, spec)| spec.width == "128")
        {
            build.flag("-mno-avx2").flag("-msse2");
        }
    }

    if let Some((dir, _, spec)) = &prebuilt {
        build.define("STIM_RS_PREBUILT_WIDTH", Some(spec.width));
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    build.compile("stim-cxx-bridge");
    if let Some((_, _, spec)) = prebuilt {
        println!("cargo:rustc-link-lib=static={}", spec.link_name);
    }
}

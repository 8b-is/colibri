use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn run_checked(cmd: &mut Command, label: &str) {
    let status = cmd
        .status()
        .unwrap_or_else(|err| panic!("failed to spawn {label}: {err}"));
    assert!(status.success(), "{label} failed with status {status}");
}

fn build_macos_metal(manifest_dir: &Path, out_dir: &Path, target_arch: &str) {
    let clang_arch = match target_arch {
        "aarch64" => "arm64",
        "x86_64" => "x86_64",
        other => panic!("unsupported macOS target arch for colibri_metal_resident: {other}"),
    };

    let metal_src = manifest_dir.join("shaders/colibri_mlx_quant.metal");
    let air_out = out_dir.join("colibri_mlx_quant.air");
    let metallib_out = out_dir.join("colibri_mlx_quant.metallib");

    run_checked(
        Command::new("xcrun")
            .args(["-sdk", "macosx", "metal", "-O3", "-c"])
            .arg(&metal_src)
            .arg("-o")
            .arg(&air_out),
        "xcrun metal compile",
    );

    run_checked(
        Command::new("xcrun")
            .args(["-sdk", "macosx", "metallib"])
            .arg(&air_out)
            .arg("-o")
            .arg(&metallib_out),
        "xcrun metallib link",
    );

    let bridge_src = manifest_dir.join("ffi/colibri_metal_resident.m");
    let bridge_obj = out_dir.join("colibri_metal_resident.o");
    let bridge_lib = out_dir.join("libcolibri_metal_resident.a");

    run_checked(
        Command::new("xcrun")
            .args([
                "clang",
                "-fobjc-arc",
                "-O3",
                "-Wall",
                "-Wextra",
                "-Wno-unused-parameter",
                "-arch",
                clang_arch,
                "-c",
            ])
            .arg(&bridge_src)
            .arg("-o")
            .arg(&bridge_obj),
        "xcrun clang colibri_metal_resident.m",
    );

    if bridge_lib.exists() {
        let _ = fs::remove_file(&bridge_lib);
    }

    run_checked(
        Command::new("ar")
            .args(["rcs"])
            .arg(&bridge_lib)
            .arg(&bridge_obj),
        "ar libcolibri_metal_resident.a",
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=colibri_metal_resident");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-cfg=has_colibri_metal");
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_colibri_metal)");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=shaders/colibri_mlx_quant.metal");
    println!("cargo:rerun-if-changed=ffi/colibri_metal_resident.m");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    if target_os == "macos" {
        build_macos_metal(&manifest_dir, &out_dir, &target_arch);
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    compile_macos_scstream_bridge();
}

fn compile_macos_scstream_bridge() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let src = "src/macos_capture/scstream_bridge.m";
    println!("cargo:rerun-if-changed={src}");

    let out_dir = std::path::PathBuf::from(
        std::env::var("OUT_DIR").expect("OUT_DIR must be set by Cargo"),
    );
    let obj_path = out_dir.join("scstream_bridge.o");
    let lib_path = out_dir.join("libobsyc_scstream.a");

    let arch = match std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("aarch64") => "arm64",
        Ok("x86_64") => "x86_64",
        _ => "arm64",
    };

    let status = std::process::Command::new("clang")
        .args([
            "-fobjc-arc",
            "-O2",
            "-arch",
            arch,
            "-mmacosx-version-min=14.0",
            "-c",
            src,
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("failed to invoke clang for scstream_bridge.m");
    assert!(status.success(), "clang failed to compile {src}");

    let ar_status = std::process::Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar for libobsyc_scstream.a");
    assert!(
        ar_status.success(),
        "ar failed to archive libobsyc_scstream.a"
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=obsyc_scstream");
    for framework in [
        "ScreenCaptureKit",
        "CoreMedia",
        "CoreVideo",
        "CoreGraphics",
        "Foundation",
    ] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
}

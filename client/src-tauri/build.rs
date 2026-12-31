use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

/// 占位前端页面，在未运行 `pnpm build` 的 dev/test 环境下满足 `frontendDist` 校验。
const PLACEHOLDER_INDEX_HTML: &str =
    "<!DOCTYPE html><html><body>Frontend not built. Run <code>pnpm build</code> first.</body></html>";

fn main() {
    // Rebuild embedded Windows resources when the application icons or client version change.
    println!("cargo:rerun-if-changed=icons/icon.ico");
    println!("cargo:rerun-if-changed=icons/icon.png");
    println!("cargo:rerun-if-changed=../package.json");

    // Cargo 会并行执行 `mxu/build.rs` 与 `obsyc-web/build.rs`：
    // - `tauri_build::build()` 仅在 `../dist` 已存在时才会发出 `cargo:rerun-if-changed=../dist`；
    // - release 构建下 `tauri::tauri_build_context!()` 也要求 `frontendDist` 目录存在。
    // 使用 `create_dir_all` + `create_new(true)` 保证并行初始化时既不产生 Windows 文件竞争，
    // 也不会覆盖已经由 `pnpm build` 构建好的真实前端页面。
    let dist_dir = Path::new("../dist");
    let _ = fs::create_dir_all(dist_dir);
    if let Ok(mut file) = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dist_dir.join("index.html"))
    {
        let _ = file.write_all(PLACEHOLDER_INDEX_HTML.as_bytes());
    }
    // What is in `tests/` starts Tauri, and that asks Windows for version 6 of its dialogs. The app gets this from its own manifest.
    if std::env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|env| env == "msvc") {
        println!("cargo:rustc-link-arg-tests=/MANIFEST:EMBED");
        println!("cargo:rustc-link-arg-tests=/MANIFESTDEPENDENCY:type='win32' name='Microsoft.Windows.Common-Controls' version='6.0.0.0' processorArchitecture='*' publicKeyToken='6595b64144ccf1df' language='*'");
    }
    // Generate embedded assets before rustc records their timestamps for the test build.
    let attributes = tauri_build::Attributes::new().codegen(tauri_build::CodegenContext::new());
    tauri_build::try_build(attributes).expect("generate Tauri build context");
}

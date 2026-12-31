use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

/// 占位前端页面，在未运行 `pnpm build` 的 dev/test 环境下满足 `rust-embed` 目录校验。
const PLACEHOLDER_INDEX_HTML: &str =
    "<!DOCTYPE html><html><body>Frontend not built. Run <code>pnpm build</code> first.</body></html>";

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../../../dist");

    // `rust-embed` 在编译期要求目录存在；与 `mxu/build.rs` 并行执行时通过
    // `create_dir_all` + `create_new(true)` 原子创建占位 `index.html`，
    // 避免 Windows 并发截断写入竞争，也不会覆盖真实前端构建产物。
    let dist_dir = Path::new("../../../dist");
    let _ = fs::create_dir_all(dist_dir);
    if let Ok(mut file) = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dist_dir.join("index.html"))
    {
        let _ = file.write_all(PLACEHOLDER_INDEX_HTML.as_bytes());
    }
}

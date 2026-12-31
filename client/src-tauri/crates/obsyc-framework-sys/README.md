<!-- markdownlint-disable MD033 MD041 -->
<p align="center">
  <img alt="LOGO" src="https://cdn.jsdelivr.net/gh/ObsycAssistantArknights/design@main/v1/icons/obsyc-logo_512x512.png" width="256" height="256" />
</p>

<h1 align="center">ObsycFramework Rust Binding</h1>

<div align="center">
  <div>
    <a href="https://github.com/ObsycXYZ/obsyc-framework-rs/blob/main/LICENSE.md">
      <img alt="license" src="https://img.shields.io/github/license/ObsycXYZ/obsyc-framework-rs">
    </a>
    <a href="https://crates.io/crates/obsyc-framework">
      <img alt="crates.io" src="https://img.shields.io/crates/v/obsyc-framework">
    </a>
    <a href="https://docs.rs/obsyc-framework">
      <img alt="docs.rs" src="https://img.shields.io/docsrs/obsyc-framework">
    </a>
  </div>
  <div>
    <a href="https://github.com/ObsycXYZ/ObsycFramework/releases/latest">
      <img alt="obsyc framework" src="https://img.shields.io/github/v/release/ObsycXYZ/ObsycFramework?label=ObsycFramework">
    </a>
  </div>
</div>

<br />

<p align="center">
  English | <a href="https://github.com/ObsycXYZ/obsyc-framework-rs/blob/main/README_zh.md">简体中文</a>
</p>

<p align="center">
Rust bindings for <a href="https://github.com/ObsycXYZ/ObsycFramework">ObsycFramework</a>, a next-generation automation framework based on image recognition.
</p>

## ✨ Features

- **Idiomatic Rust** - Ergonomic safe wrappers with `Result` error handling and strict typing.
- **Dual Linking Modes** - Choose between **Static** linking or runtime **Dynamic** loading with automatic SDK setup.
- **Full Capabilities** - Complete coverage of Tasker pipelines, Resources, Controllers, and custom extensions.
- **Zero-Overhead FFI** - Direct bindings via `bindgen` ensuring C++ level performance with Rust safety.

## 📦 Installation

### 1. Add Dependency

```toml
[dependencies]
obsyc-framework = "1"
```

### 2. Download SDK

Download from [ObsycFramework Releases](https://github.com/ObsycXYZ/ObsycFramework/releases/latest):

| Platform | Architecture | Download |
| -------- | ------------ | -------- |
| Windows  | x86_64       | `OBSYC-win-x86_64-*.zip` |
| Windows  | aarch64      | `OBSYC-win-aarch64-*.zip` |
| Linux    | x86_64       | `OBSYC-linux-x86_64-*.zip` |
| Linux    | aarch64      | `OBSYC-linux-aarch64-*.zip` |
| macOS    | x86_64       | `OBSYC-macos-x86_64-*.zip` |
| macOS    | aarch64      | `OBSYC-macos-aarch64-*.zip` |

### 3. Extract to Project

```
my-project/
├── Cargo.toml
├── src/
│   └── main.rs
└── OBSYC-win-x86_64-v5.4.1/    # Extracted SDK
    ├── bin/
    ├── lib/
    └── include/
```

Or set `OBSYC_SDK_PATH` environment variable.

### 4. Build & Run

```bash
cargo build
cargo run
```

> DLLs are automatically copied to `target/debug/` or `target/release/`.

## 🔗 Linking Modes

ObsycFramework Rust Binding supports two linking modes: **Static** (default) and **Dynamic**.

### Static Linking (Default)

- **Initialization**: Automatic. No extra code required.
- **Behavior**: The OS loader handles DLL loading at startup.
- **Requirement**: `ObsycFramework.dll` (or `.so`/`.dylib`) must be in the system search path (usually next to the executable).
- **Usage**:
  ```toml
  [dependencies]
  obsyc-framework = "1"
  ```

### Dynamic Linking

- **Initialization**: Manual. You must call `load_library` before using any API.
- **Behavior**: Your code loads the DLL at runtime from a custom path.
- **Requirement**: A valid path to the DLL file.
- **Usage**:
  ```toml
  [dependencies]
  obsyc-framework = { version = "1", features = ["dynamic"] }
  ```
  And in your code:
  ```rust
  // Must be called before any other API
  obsyc_framework::load_library(std::path::Path::new("path/to/ObsycFramework.dll"))?;
  ```

## 🚀 Quick Start

```rust
use obsyc_framework::toolkit::Toolkit;
use obsyc_framework::controller::Controller;
use obsyc_framework::resource::Resource;
use obsyc_framework::tasker::Tasker;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [Dynamic only] Load ObsycFramework library
    #[cfg(feature = "dynamic")]
    obsyc_framework::load_library(std::path::Path::new("ObsycFramework.dll"))?;

    Toolkit::init_option("./", "{}")?;

    let devices = Toolkit::find_adb_devices()?;
    if devices.is_empty() {
        eprintln!("No ADB device found");
        return Ok(());
    }

    let device = &devices[0];
    let controller = Controller::new_adb(
        device.adb_path.to_str().unwrap(),
        &device.address,
        &device.config.to_string(),
        None,
    )?;
    controller.post_connection()?;

    let resource = Resource::new()?;
    resource.post_bundle("./resource")?;

    let tasker = Tasker::new()?;
    tasker.bind_controller(&controller)?;
    tasker.bind_resource(&resource)?;

    if !tasker.inited() {
        eprintln!("Failed to initialize OBSYC");
        return Ok(());
    }

    tasker.post_task("Startup", "{}")?;
    println!("Task started!");

    Ok(())
}
```

## 🔧 Features

| Feature | Description | Default |
|---------|-------------|---------|
| `toolkit` | Device discovery utilities | ✅ |
| `adb` | ADB controller support | ✅ |
| `win32` | Win32 controller (Windows) | ✅ |
| `custom` | Custom recognizer/action | ✅ |
| `image` | `image` crate integration | ❌ |

## 📚 Documentation

- [API Documentation](https://docs.rs/obsyc-framework)
- [ObsycFramework Docs](https://github.com/ObsycXYZ/ObsycFramework/tree/main/docs)

## 📄 License

LGPL-3.0 - see [LICENSE](LICENSE.md)

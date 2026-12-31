//! DXGI ordinals are DirectML device IDs, not persistent hardware identities.

#[derive(serde::Serialize)]
pub struct DirectmlAdapter {
    id: Option<String>,
    index: u32,
    name: String,
    #[serde(rename = "indirectDisplay")]
    indirect_display: bool,
}

#[cfg(not(windows))]
pub async fn directml_adapters() -> Result<Vec<DirectmlAdapter>, String> {
    Ok(Vec::new())
}

#[cfg(windows)]
pub async fn directml_adapters() -> Result<Vec<DirectmlAdapter>, String> {
    tokio::task::spawn_blocking(enumerate)
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

#[cfg(windows)]
fn enumerate() -> windows::core::Result<Vec<DirectmlAdapter>> {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_ERROR_NOT_FOUND,
    };
    // SAFETY: windows-rs owns and releases the factory and each returned adapter.
    let factory = unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }?;
    let mut devices = Vec::new();
    for index in 0.. {
        let adapter = match unsafe { factory.EnumAdapters1(index) } {
            Ok(adapter) => adapter,
            Err(error) if error.code() == DXGI_ERROR_NOT_FOUND => break,
            Err(error) => return Err(error),
        };
        let desc = unsafe { adapter.GetDesc1() }?;
        let name = decode_wide_string(&desc.Description);
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 || name.contains("Basic Render") {
            continue;
        }
        let driver = indirect_display_driver(desc.AdapterLuid);
        devices.push(DirectmlAdapter {
            id: adapter_id(&desc),
            index,
            indirect_display: driver.is_some(),
            name: driver.filter(|s| !s.is_empty()).unwrap_or(name),
        });
    }
    Ok(devices)
}

/// D3DKMT_ADAPTERTYPE bitfields. Match ort_ctypes, including for USB displays
/// and virtual machines. A ROOT path or a shared DXGI name alone proves nothing.
#[cfg(any(windows, test))]
fn is_indirect_display(flags: u32) -> bool {
    const RENDER_SUPPORTED: u32 = 1 << 0;
    const INDIRECT_DISPLAY_DEVICE: u32 = 1 << 6;
    flags & INDIRECT_DISPLAY_DEVICE != 0 && flags & RENDER_SUPPORTED == 0
}

/// DXGI can report the backing GPU's name for every indirect display. Query
/// the display side by LUID. Some("") keeps the classification on older WDDM.
#[cfg(windows)]
fn indirect_display_driver(luid: windows::Win32::Foundation::LUID) -> Option<String> {
    use windows::Wdk::Graphics::Direct3D::*;

    let mut open = D3DKMT_OPENADAPTERFROMLUID {
        AdapterLuid: luid,
        ..Default::default()
    };
    // SAFETY: each query uses its documented output type and byte size. No
    // pointers escape the calls. Close the acquired handle on every outcome.
    unsafe {
        if D3DKMTOpenAdapterFromLuid(&mut open).is_err() {
            return None;
        }
        let mut kind = D3DKMT_ADAPTERTYPE::default();
        let status = D3DKMTQueryAdapterInfo(&mut D3DKMT_QUERYADAPTERINFO {
            hAdapter: open.hAdapter,
            Type: KMTQAITYPE_ADAPTERTYPE,
            pPrivateDriverData: std::ptr::from_mut(&mut kind).cast(),
            PrivateDriverDataSize: std::mem::size_of_val(&kind) as u32,
        });
        let indirect = status.is_ok() && is_indirect_display(kind.Anonymous.Value);
        let mut driver = D3DKMT_DRIVER_DESCRIPTION::default();
        let named = indirect
            && D3DKMTQueryAdapterInfo(&mut D3DKMT_QUERYADAPTERINFO {
                hAdapter: open.hAdapter,
                Type: KMTQAITYPE_DRIVER_DESCRIPTION,
                pPrivateDriverData: std::ptr::from_mut(&mut driver).cast(),
                PrivateDriverDataSize: std::mem::size_of_val(&driver) as u32,
            })
            .is_ok();
        let _ = D3DKMTCloseAdapter(&D3DKMT_CLOSEADAPTER {
            hAdapter: open.hAdapter,
        });
        match (indirect, named) {
            (false, _) => None,
            (true, false) => Some(String::new()),
            (true, true) => Some(decode_wide_string(&driver.DriverDescription)),
        }
    }
}

/// Match ctypes WCHAR fields even when the buffer contains data after the terminator.
#[cfg(any(windows, test))]
fn decode_wide_string(buffer: &[u16]) -> String {
    let end = buffer
        .iter()
        .position(|&unit| unit == 0)
        .unwrap_or(buffer.len());
    String::from_utf16_lossy(&buffer[..end])
}

/// Match ort_ctypes._adapter_id. Never expose the PnP path to clients or logs.
#[cfg(windows)]
fn adapter_id(desc: &windows::Win32::Graphics::Dxgi::DXGI_ADAPTER_DESC1) -> Option<String> {
    use windows::Win32::Devices::Display::{
        DisplayConfigGetDeviceInfo, DISPLAYCONFIG_ADAPTER_NAME,
        DISPLAYCONFIG_DEVICE_INFO_GET_ADAPTER_NAME,
    };
    let mut info = DISPLAYCONFIG_ADAPTER_NAME::default();
    info.header.r#type = DISPLAYCONFIG_DEVICE_INFO_GET_ADAPTER_NAME;
    info.header.size = std::mem::size_of_val(&info) as u32;
    info.header.adapterId = desc.AdapterLuid;
    // SAFETY: header starts the correctly sized DISPLAYCONFIG_ADAPTER_NAME packet.
    let status = unsafe { DisplayConfigGetDeviceInfo(&mut info.header) };
    let path = decode_wide_string(&info.adapterDevicePath);
    // A LUID may be reused on reboot. Keep unidentifiable devices automatic-only.
    if status != 0 || path.is_empty() {
        return None;
    }
    Some(fingerprint(
        desc.VendorId,
        desc.DeviceId,
        desc.SubSysId,
        &path,
    ))
}

#[cfg(any(windows, test))]
fn fingerprint(vendor: u32, device: u32, subsystem: u32, path: &str) -> String {
    use sha2::{Digest, Sha256};
    let identity = path.to_ascii_lowercase();
    let key = format!("{vendor:08x}:{device:08x}:{subsystem:08x}:{identity}");
    format!("{:x}", Sha256::digest(key.as_bytes()))
}

#[test]
fn only_indirect_displays_without_render_support_are_marked() {
    assert!(is_indirect_display(0x342)); // GameViewer
    assert!(!is_indirect_display(0x343)); // render capable
    assert!(!is_indirect_display(0x231b)); // RTX 3060
    assert!(!is_indirect_display(0));
}

#[test]
fn wide_strings_stop_at_the_first_nul() {
    let name: Vec<_> = "显卡\0Basic Render\0".encode_utf16().collect();
    assert_eq!(decode_wide_string(&name), "显卡");
    assert_eq!(decode_wide_string(&[0, 65]), "");
    assert_eq!(decode_wide_string(&[65, 66]), "AB");
}

#[test]
fn fingerprint_matches_agent() {
    assert_eq!(
        fingerprint(0x10de, 0x1234, 5, "PCI#TEST"),
        "aff85b8472b8a0acf8e4e5571f5d4890091a73f30e8e34f23ce033fe7d946690"
    );
}

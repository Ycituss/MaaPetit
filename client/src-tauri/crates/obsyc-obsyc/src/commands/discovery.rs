//! Each search publishes only its own successful result. No native work holds the cache lock.

pub(super) use super::toolkit::diagnose_windows;
pub use super::toolkit::Win32Window;
use super::toolkit::{find_windows, wlroots_sockets, LinuxToolkit};
use log::info;
use obsyc_framework::toolkit::Toolkit;
use serde::{Deserialize, Serialize};
use std::sync::Mutex;

/// ADB 设备信息
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdbDevice {
    pub name: String,
    pub adb_path: String,
    pub address: String,
    #[serde(with = "u64_as_string")]
    pub screencap_methods: u64,
    #[serde(with = "u64_as_string")]
    pub input_methods: u64,
    pub config: String,
}

/// 将 u64 序列化/反序列化为字符串，避免 JavaScript 精度丢失
mod u64_as_string {
    use serde::{de::Error as DeserializeError, Deserialize, Deserializer, Serializer};

    pub fn serialize<S>(value: &u64, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&value.to_string())
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<u64, D::Error>
    where
        D: Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(DeserializeError::custom)
    }
}

/// gamescope 实例（同一 display 上的截图节点 + libei 输入 socket）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GamescopeInstance {
    pub display_no: u32,
    pub pipewire_node_id: u32,
    pub eis_socket_path: String,
}

#[derive(Default, Clone)]
pub(super) struct Snapshot {
    pub adb: Vec<AdbDevice>,
    pub windows: Vec<Win32Window>,
    pub sockets: Vec<String>,
    pub gamescope: Vec<GamescopeInstance>,
}

#[derive(Default)]
pub(super) struct Devices(Mutex<Snapshot>);

impl Devices {
    pub(super) fn snapshot(&self) -> Result<Snapshot, String> {
        self.0
            .lock()
            .map(|data| data.clone())
            .map_err(|e| e.to_string())
    }

    fn publish<T: Clone>(
        &self,
        result: Vec<T>,
        dest: fn(&mut Snapshot) -> &mut Vec<T>,
    ) -> Result<Vec<T>, String> {
        let copy = result.clone();
        let mut data = self.0.lock().map_err(|e| e.to_string())?;
        *dest(&mut data) = copy;
        Ok(result)
    }

    pub(super) fn find_adb(&self) -> Result<Vec<AdbDevice>, String> {
        let devices = Toolkit::find_adb_devices().map_err(|e| e.to_string())?;

        let result_devices: Vec<AdbDevice> = devices
            .into_iter()
            .map(|d| AdbDevice {
                name: d.name,
                adb_path: d.adb_path.to_string_lossy().to_string(),
                address: d.address,
                screencap_methods: d.screencap_methods,
                input_methods: d.input_methods,
                config: d.config.to_string(),
            })
            .collect();
        info!("find_adb_devices: {} device(s)", result_devices.len());
        self.publish(result_devices, |s| &mut s.adb)
    }

    pub(super) fn find_windows(
        &self,
        class_regex: Option<String>,
        window_regex: Option<String>,
    ) -> Result<Vec<Win32Window>, String> {
        let windows = find_windows(class_regex, window_regex)?;
        self.publish(windows, |s| &mut s.windows)
    }

    pub(super) fn find_sockets(&self) -> Result<Vec<String>, String> {
        let result_sockets = wlroots_sockets()?;
        info!(
            "find_wlroots_sockets: {} wlroots socket(s)",
            result_sockets.len()
        );
        self.publish(result_sockets, |s| &mut s.sockets)
    }

    pub(super) fn find_gamescope(&self) -> Result<Vec<GamescopeInstance>, String> {
        let instances = LinuxToolkit::load()?.gamescope_instances()?;

        let result_instances: Vec<GamescopeInstance> = instances
            .into_iter()
            .map(|i| GamescopeInstance {
                display_no: i.display_no,
                pipewire_node_id: i.pipewire_node_id,
                eis_socket_path: i.eis_socket_path,
            })
            .collect();

        info!(
            "find_gamescope_instances: {} instance(s)",
            result_instances.len()
        );
        self.publish(result_instances, |s| &mut s.gamescope)
    }
}

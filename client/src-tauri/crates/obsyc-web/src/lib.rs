//! Web 服务器
//!
//! 基于 axum 提供 HTTP API，供浏览器客户端（本机/局域网/公网）访问。
//! 桌面端的页面在同一个进程里问同一批地址（`inside.rs`）；只有它能做的事另有 Tauri 命令。

use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Query, Request, State,
    },
    http::{header, HeaderMap, HeaderValue, Method, StatusCode},
    middleware::{self, Next},
    response::IntoResponse,
    routing::post,
    Json, Router,
};
#[cfg(not(debug_assertions))]
use rust_embed::RustEmbed;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use tower_http::cors::{AllowOrigin, CorsLayer};

use obsyc_aggregator::{
    AggregatorError, AggregatorFetchRequest, AggregatorMutateRequest, AggregatorState,
};
use obsyc_config::AppConfigState;
use obsyc_obsyc::{
    diagnose_win32_windows, emit_callback_event, emit_config_changed, emit_state_changed,
    find_adb_devices, find_gamescope_instances, find_win32_windows, find_wlroots_sockets,
    get_cached_image, post_screencap, AgentConfig, ControllerConfig, EventBus, ObsycState,
    ReleaseControllerOutcome, TaskConfig, TaskStart,
};

mod account;
mod aggregator;
pub use aggregator::publication;
mod assets;
#[cfg(test)]
mod cases;
mod credentials;
mod diagnostics;
mod frontend;
pub mod living_icons;
mod logs;
pub mod music_library;
mod notifications;
mod project;
mod server;
mod session;
mod socket;
mod updates;
pub use server::{ServerHandle, WebServer, WebSettings};
pub use session::SessionSnapshot;
/// Web 服务器默认监听端口
pub const DEFAULT_PORT: u16 = 12701;
/// 端口搜索范围上限
const MAX_PORT_ATTEMPTS: u16 = 10;

/// 创建并绑定不可被子进程继承的异步 TcpListener。
///
/// `tokio::net::TcpListener::bind` 在 Windows 下经由 `mio` 调用 `WinSock::socket()`，
/// 默认未设置 `WSA_FLAG_NO_HANDLE_INHERIT`，导致监听套接字及其 `accept` 的连接句柄
/// 会在 `Command::spawn()`（如 Agent 子进程或 `tauri::process::restart()` 拉起的新进程）
/// 时被子进程继承；只要任一子进程尚未退出，原端口就会永久滞留在 `LISTENING` 状态，
/// 造成客户端每次重启都被迫回退到 `port + 1` 且无法退回。
///
/// 改用 `std::net::TcpListener::bind`（Windows 底层原子使用 `WSA_FLAG_NO_HANDLE_INHERIT`，
/// Unix 使用 `SOCK_CLOEXEC`），并在 Windows 下额外清除 `HANDLE_FLAG_INHERIT` 后转为非阻塞
/// `tokio::net::TcpListener`。
fn bind_non_inheritable_listener(addr: SocketAddr) -> std::io::Result<tokio::net::TcpListener> {
    let std_listener = std::net::TcpListener::bind(addr)?;
    #[cfg(windows)]
    disable_socket_inheritance(&std_listener)?;
    std_listener.set_nonblocking(true)?;
    tokio::net::TcpListener::from_std(std_listener)
}

#[cfg(windows)]
fn disable_socket_inheritance(listener: &std::net::TcpListener) -> std::io::Result<()> {
    use std::os::windows::io::AsRawSocket;
    use windows::Win32::Foundation::{
        SetHandleInformation, HANDLE, HANDLE_FLAGS, HANDLE_FLAG_INHERIT,
    };

    let raw = listener.as_raw_socket() as *mut std::ffi::c_void;
    unsafe {
        SetHandleInformation(HANDLE(raw), HANDLE_FLAG_INHERIT.0, HANDLE_FLAGS(0))
            .map_err(|e| std::io::Error::from_raw_os_error(e.code().0))?;
    }
    Ok(())
}

/// 探测本机局域网 IP（UDP 连接不发送数据，仅通过路由表推导本地地址）
fn detect_local_ip() -> Option<Ipv4Addr> {
    let socket = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("223.5.5.5:80").ok()?;
    match socket.local_addr().ok()?.ip() {
        IpAddr::V4(ip) => Some(ip),
        IpAddr::V6(_) => None,
    }
}

/// Whether an address belongs to the RFC 6598 shared address space used by Tailscale.
fn is_cgnat(ip: Ipv4Addr) -> bool {
    let octets = ip.octets();
    octets[0] == 100 && (64..=127).contains(&octets[1])
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WebServerInfo {
    running: bool,
    port: Option<u16>,
    allow_lan_access: bool,
    lan_addresses: Vec<LanAddress>,
    /// Effective trusted public origin currently in force (config or env fallback).
    effective_public_origin: Option<String>,
    /// Origin of the effective public origin: "config", "env" or "none".
    public_origin_source: &'static str,
}

#[derive(serde::Serialize)]
struct LanAddress {
    ip: Ipv4Addr,
    name: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum AddressTier {
    EthernetOrWifi,
    UnknownPrivate,
    VirtualPrivate,
    Other,
    LinkLocalOrTest,
}

impl LanAddress {
    fn tier(&self) -> AddressTier {
        let ip = self.ip;
        if is_cgnat(ip) {
            return AddressTier::VirtualPrivate;
        }
        if !ip.is_private() {
            return if ip.is_link_local()
                || ip.is_documentation()
                || matches!(ip.octets(), [198, 18 | 19, ..])
            {
                AddressTier::LinkLocalOrTest
            } else {
                AddressTier::Other
            };
        }

        // sysinfo 只提供接口名，名称仅用于推荐，不据此排除任何网卡。
        let name = self.name.trim().to_ascii_lowercase();
        if [
            "vethernet",
            "veth",
            "hyper-v",
            "wsl",
            "vmware",
            "vmnet",
            "vbox",
            "virtualbox",
            "docker",
            "br-",
            "virbr",
            "tun",
            "tap",
            "wireguard",
            "tailscale",
            "wintun",
        ]
        .iter()
        .any(|prefix| name.starts_with(prefix))
            || name.contains("virtual")
        {
            return AddressTier::VirtualPrivate;
        }
        if [
            "ethernet",
            "以太网",
            "乙太網路",
            "wi-fi",
            "wifi",
            "wlan",
            "无线局域网",
            "eth",
            "enp",
            "eno",
            "ens",
            "enx",
            "wlp",
            "wlx",
        ]
        .iter()
        .any(|prefix| name.starts_with(prefix))
        {
            return AddressTier::EthernetOrWifi;
        }
        AddressTier::UnknownPrivate
    }
}

fn rank_addresses(mut addresses: Vec<LanAddress>, route: Option<Ipv4Addr>) -> Vec<LanAddress> {
    // Windows 上 sysinfo 会跳过无硬件地址的网卡，补回可确认的出口地址。
    if let Some(ip) = route.filter(|ip| !addresses.iter().any(|a| a.ip == *ip)) {
        addresses.push(LanAddress {
            ip,
            name: String::new(),
        });
    }
    addresses.retain(|a| !a.ip.is_loopback() && (1..224).contains(&a.ip.octets()[0]));
    // 出口可能是 TUN。仅在同一优先级内优先选出口地址。
    addresses.sort_by_cached_key(|a| (a.tier(), Some(a.ip) != route, a.ip, a.name.clone()));
    // 同一 IP 出现在不同优先级时可能不相邻，只保留排名最高的接口。
    let mut seen = std::collections::HashSet::new();
    addresses.retain(|a| seen.insert(a.ip));
    addresses
}

pub fn web_server_info(
    listener: Option<(u16, bool)>,
    effective_public_origin: Option<String>,
    public_origin_source: &'static str,
) -> WebServerInfo {
    let allow_lan_access = listener.is_some_and(|(_, lan)| lan);
    let mut addresses = Vec::new();
    if allow_lan_access {
        for (name, interface) in &sysinfo::Networks::new_with_refreshed_list() {
            for network in interface.ip_networks() {
                if let IpAddr::V4(ip) = network.addr {
                    addresses.push(LanAddress {
                        ip,
                        name: name.clone(),
                    });
                }
            }
        }
        #[cfg(windows)]
        addresses.extend(enumerate_windows_macless_ipv4());
        addresses = rank_addresses(addresses, detect_local_ip());
    }
    WebServerInfo {
        running: listener.is_some(),
        port: listener.map(|(port, _)| port),
        allow_lan_access,
        lan_addresses: addresses,
        effective_public_origin,
        public_origin_source,
    }
}

#[cfg(any(windows, test))]
fn ipv4_from_sockaddr_bytes(bytes: &[u8], ipv4_family: u16) -> Option<Ipv4Addr> {
    if bytes.len() < 8 || u16::from_ne_bytes([bytes[0], bytes[1]]) != ipv4_family {
        return None;
    }
    Some(Ipv4Addr::new(bytes[4], bytes[5], bytes[6], bytes[7]))
}

/// Enumerate IPv4 addresses on Windows adapters without a hardware address, such as Wintun.
#[cfg(windows)]
fn enumerate_windows_macless_ipv4() -> Vec<LanAddress> {
    use windows::Win32::Foundation::{ERROR_BUFFER_OVERFLOW, ERROR_SUCCESS};
    use windows::Win32::NetworkManagement::IpHelper::{
        GetAdaptersAddresses, GAA_FLAG_SKIP_ANYCAST, GAA_FLAG_SKIP_DNS_SERVER,
        GAA_FLAG_SKIP_MULTICAST, GET_ADAPTERS_ADDRESSES_FLAGS, IP_ADAPTER_ADDRESSES_LH,
        IP_ADAPTER_UNICAST_ADDRESS_LH,
    };
    use windows::Win32::Networking::WinSock::{AF_INET, SOCKADDR_IN};

    let flags = GET_ADAPTERS_ADDRESSES_FLAGS(
        GAA_FLAG_SKIP_ANYCAST.0 | GAA_FLAG_SKIP_MULTICAST.0 | GAA_FLAG_SKIP_DNS_SERVER.0,
    );
    let mut size = 0u32;
    let result = unsafe { GetAdaptersAddresses(AF_INET.0 as u32, flags, None, None, &mut size) };
    if result != ERROR_BUFFER_OVERFLOW.0 || size == 0 {
        return Vec::new();
    }

    const MAX_ADAPTER_BUFFER_SIZE: u32 = 16 * 1024 * 1024;
    let mut allocation = None;
    for attempt in 0..=3 {
        if size == 0 || size > MAX_ADAPTER_BUFFER_SIZE {
            return Vec::new();
        }
        let mut buffer = vec![0u64; (size as usize).div_ceil(std::mem::size_of::<u64>())];
        let buffer_start = buffer.as_mut_ptr() as usize;
        let buffer_len = buffer.len() * std::mem::size_of::<u64>();
        let Some(buffer_end) = buffer_start.checked_add(buffer_len) else {
            return Vec::new();
        };
        let adapters = buffer.as_mut_ptr().cast::<IP_ADAPTER_ADDRESSES_LH>();
        let mut required_size = size;
        let result = unsafe {
            GetAdaptersAddresses(
                AF_INET.0 as u32,
                flags,
                None,
                Some(adapters),
                &mut required_size,
            )
        };
        if result == ERROR_SUCCESS.0 {
            allocation = Some((buffer, buffer_start, buffer_end));
            break;
        }
        if result != ERROR_BUFFER_OVERFLOW.0
            || attempt == 3
            || required_size == 0
            || required_size > MAX_ADAPTER_BUFFER_SIZE
        {
            return Vec::new();
        }
        size = required_size;
    }

    let Some((mut buffer, buffer_start, buffer_end)) = allocation else {
        return Vec::new();
    };
    let buffer_len = buffer_end - buffer_start;
    let adapters = buffer.as_mut_ptr().cast::<IP_ADAPTER_ADDRESSES_LH>();

    fn contains_range(start: usize, end: usize, pointer: *const u8, len: usize) -> bool {
        let address = pointer as usize;
        address >= start && address <= end && len <= end - address
    }

    unsafe fn read_name(pointer: *const u16, start: usize, end: usize) -> String {
        let address = pointer as usize;
        if address < start || address >= end || !address.is_multiple_of(std::mem::align_of::<u16>())
        {
            return String::new();
        }
        let max_units = (end - address) / std::mem::size_of::<u16>();
        let units = unsafe { std::slice::from_raw_parts(pointer, max_units) };
        let length = units
            .iter()
            .position(|unit| *unit == 0)
            .unwrap_or(max_units);
        String::from_utf16_lossy(&units[..length])
    }

    let mut addresses = Vec::new();
    unsafe {
        let mut adapter = adapters;
        let adapter_limit = buffer_len / std::mem::size_of::<IP_ADAPTER_ADDRESSES_LH>() + 1;
        for _ in 0..adapter_limit {
            if adapter.is_null()
                || !(adapter as usize)
                    .is_multiple_of(std::mem::align_of::<IP_ADAPTER_ADDRESSES_LH>())
                || !contains_range(
                    buffer_start,
                    buffer_end,
                    adapter.cast(),
                    std::mem::size_of::<IP_ADAPTER_ADDRESSES_LH>(),
                )
            {
                break;
            }
            let info = &*adapter;
            if info.PhysicalAddressLength == 0 {
                let mut name = read_name(info.FriendlyName.0, buffer_start, buffer_end);
                if name.is_empty() {
                    name = read_name(info.Description.0, buffer_start, buffer_end);
                }

                let mut unicast = info.FirstUnicastAddress;
                let unicast_limit =
                    buffer_len / std::mem::size_of::<IP_ADAPTER_UNICAST_ADDRESS_LH>() + 1;
                for _ in 0..unicast_limit {
                    if unicast.is_null()
                        || !(unicast as usize)
                            .is_multiple_of(std::mem::align_of::<IP_ADAPTER_UNICAST_ADDRESS_LH>())
                        || !contains_range(
                            buffer_start,
                            buffer_end,
                            unicast.cast(),
                            std::mem::size_of::<IP_ADAPTER_UNICAST_ADDRESS_LH>(),
                        )
                    {
                        break;
                    }
                    let unicast_info = &*unicast;
                    let socket_address = unicast_info.Address.lpSockaddr;
                    if unicast_info.Address.iSockaddrLength
                        >= std::mem::size_of::<SOCKADDR_IN>() as i32
                        && contains_range(
                            buffer_start,
                            buffer_end,
                            socket_address.cast(),
                            std::mem::size_of::<SOCKADDR_IN>(),
                        )
                    {
                        let bytes = std::slice::from_raw_parts(
                            socket_address.cast::<u8>(),
                            std::mem::size_of::<SOCKADDR_IN>(),
                        );
                        if let Some(ip) = ipv4_from_sockaddr_bytes(bytes, AF_INET.0) {
                            addresses.push(LanAddress {
                                ip,
                                name: name.clone(),
                            });
                        }
                    }
                    unicast = unicast_info.Next;
                }
            }
            adapter = info.Next;
        }
    }
    addresses
}

#[cfg(test)]
mod address_tests {
    use super::*;

    fn address(name: &str, ip: &str) -> LanAddress {
        LanAddress {
            name: name.to_owned(),
            ip: ip.parse().unwrap(),
        }
    }

    #[test]
    fn ethernet_precedes_vethernet_even_when_the_virtual_adapter_is_the_route() {
        for route in [None, Some(Ipv4Addr::new(172, 20, 0, 1))] {
            let ranked = rank_addresses(
                vec![
                    address("vEthernet (WSL)", "172.20.0.1"),
                    address("以太网", "192.168.1.5"),
                    address("Office", "10.0.0.1"),
                ],
                route,
            );
            let names: Vec<_> = ranked.iter().map(|a| a.name.as_str()).collect();
            assert_eq!(names, ["以太网", "Office", "vEthernet (WSL)"]);
        }
    }

    #[test]
    fn physical_adapters_use_route_before_ip_and_keep_the_best_duplicate() {
        let ranked = rank_addresses(
            vec![
                address("docker0", "172.18.0.5"),
                address("enp3s0", "10.0.0.2"),
                address("Wi-Fi", "172.18.0.5"),
                address("VMware Network Adapter VMnet8", "192.168.0.1"),
            ],
            Some(Ipv4Addr::new(172, 18, 0, 5)),
        );
        let names: Vec<_> = ranked.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, ["Wi-Fi", "enp3s0", "VMware Network Adapter VMnet8"]);
    }

    #[test]
    fn recovers_missing_route_but_never_offers_loopback() {
        let ip = Ipv4Addr::new(192, 168, 1, 2);
        assert_eq!(rank_addresses(vec![], Some(ip))[0].ip, ip);
        assert!(rank_addresses(vec![], Some(Ipv4Addr::LOCALHOST)).is_empty());
        assert!(rank_addresses(vec![], None).is_empty());
    }

    #[test]
    fn prefers_private_route_and_keeps_alternatives_in_stable_order() {
        let ips = [
            "198.18.0.1",
            "10.0.0.2",
            "192.168.0.5",
            "10.0.0.2",
            "127.0.0.1",
            "0.0.0.0",
            "224.0.0.1",
            "255.255.255.255",
            "100.64.0.2",
        ];
        for (route, expected) in [
            (
                "192.168.0.5",
                ["192.168.0.5", "10.0.0.2", "100.64.0.2", "198.18.0.1"],
            ),
            (
                "198.18.0.1",
                ["10.0.0.2", "192.168.0.5", "100.64.0.2", "198.18.0.1"],
            ),
        ] {
            let candidates = ips
                .iter()
                .map(|ip| LanAddress {
                    ip: ip.parse().unwrap(),
                    name: ip.to_string(),
                })
                .collect();
            let ranked = rank_addresses(candidates, route.parse().ok());
            let names: Vec<_> = ranked.iter().map(|a| a.name.as_str()).collect();
            assert_eq!(names, expected);
        }
    }

    #[test]
    fn sockaddr_bytes_convert_to_ipv4() {
        let bytes = [2, 0, 0, 0, 192, 168, 1, 42];
        assert_eq!(
            ipv4_from_sockaddr_bytes(&bytes, 2),
            Some(Ipv4Addr::new(192, 168, 1, 42))
        );
        assert_eq!(ipv4_from_sockaddr_bytes(&bytes, 23), None);
        assert_eq!(ipv4_from_sockaddr_bytes(&bytes[..7], 2), None);
    }

    #[test]
    fn cgnat_tailscale_address_is_ranked_as_virtual_private() {
        let tailscale = LanAddress {
            ip: "100.64.0.2".parse().unwrap(),
            name: "Tailscale".to_owned(),
        };
        assert_eq!(tailscale.tier(), AddressTier::VirtualPrivate);
        assert_eq!(
            rank_addresses(vec![tailscale], None)[0].ip,
            "100.64.0.2".parse::<Ipv4Addr>().unwrap()
        );
        assert!(!is_cgnat("100.63.255.255".parse().unwrap()));
        assert!(is_cgnat("100.64.0.0".parse().unwrap()));
        assert!(is_cgnat("100.127.255.255".parse().unwrap()));
        assert!(!is_cgnat("100.128.0.0".parse().unwrap()));
    }
}

/// axum 应用共享状态
#[derive(Clone)]
struct WebState {
    restart: Arc<tokio::sync::Notify>,
    sessions: Arc<session::Sessions>,
    aggregator: Arc<AggregatorState>,
    app_config: Arc<AppConfigState>,
    obsyc_state: Arc<ObsycState>,
    events: Arc<EventBus>,
    actual_port: u16,
    allow_lan_access: bool,
    /// Optional trusted public origin behind a reverse proxy / tunnel, e.g. https://obsyc.example.com
    public_origin: Option<String>,
    /// Where `public_origin` came from: "config", "env" or "none".
    public_origin_source: &'static str,
}

pub(crate) fn is_loopback_host(host: &str) -> bool {
    // DNS root dots are ignored only when classifying special-purpose loopback hosts.
    // Normal public origins keep strict browser Origin comparison (no dot folding).
    let trimmed = host
        .trim_end_matches('.')
        .trim_start_matches('[')
        .trim_end_matches(']');
    trimmed.eq_ignore_ascii_case("localhost") || trimmed == "127.0.0.1" || trimmed == "::1"
}

fn is_lan_host(host: &str) -> bool {
    let trimmed = host.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = trimmed.parse::<IpAddr>() {
        return match ip {
            IpAddr::V4(v4) => {
                v4.is_private() || v4.is_loopback() || v4.is_link_local() || is_cgnat(v4)
            }
            IpAddr::V6(v6) => {
                let first = v6.segments()[0];
                v6.is_loopback() || (first & 0xfe00) == 0xfc00 || (first & 0xffc0) == 0xfe80
            }
        };
    }
    trimmed.to_ascii_lowercase().ends_with(".local")
        || detect_local_ip().is_some_and(|lan| trimmed == lan.to_string())
}

/// 校验浏览器 Origin 是否在允许的本地/Tauri/局域网白名单内。
/// Normalize an authority for strict browser-Origin comparison: lowercase the
/// host and drop only its explicit default port. Trailing dots are significant
/// in browser Origins (`https://example.com` != `https://example.com.`), and
/// bracketed IPv6 literals must not be split on their internal colons.
pub(crate) fn normalize_authority(authority: &str, default_port: u16) -> String {
    let authority = authority.trim();
    let stripped = if let Some((host, port)) = authority.rsplit_once(':') {
        if (host.ends_with(']') || !host.contains(':'))
            && port.parse::<u16>().ok() == Some(default_port)
        {
            host
        } else {
            authority
        }
    } else {
        authority
    };
    stripped.to_ascii_lowercase()
}

/// Normalize an http(s) origin for case-insensitive, default-port-insensitive comparison.
/// Normalize a standard browser Origin (`http(s)://host[:port]`) for exact comparison.
/// Non-standard values (`null`, opaque schemes, paths, credentials, wildcards, invalid
/// ports) normalize to an empty string so they can never match a configured origin.
pub(crate) fn normalize_origin(origin: &str) -> String {
    let trimmed = origin.trim().trim_end_matches('/');
    let Some((scheme, authority)) = trimmed.split_once("://") else {
        return String::new();
    };
    let default_port = match scheme.to_ascii_lowercase().as_str() {
        "https" => 443,
        "http" => 80,
        _ => return String::new(),
    };
    if authority.is_empty()
        || authority.contains(['/', '?', '#', '@', '*', ' '])
        || authority.parse::<axum::http::uri::Authority>().is_err()
    {
        return String::new();
    }
    let port_part = if let Some(end) = authority.rfind(']') {
        authority[end + 1..].strip_prefix(':')
    } else {
        authority.rsplit_once(':').map(|(_, port)| port)
    };
    if let Some(port) = port_part {
        if port.parse::<u16>().ok().filter(|&v| v != 0).is_none() {
            return String::new();
        }
    }
    format!("{}://{}", scheme.to_ascii_lowercase(), normalize_authority(authority, default_port))
}

fn public_origin_default_port(public_origin: &str) -> Option<u16> {
    match public_origin.parse::<axum::http::Uri>().ok()?.scheme_str()? {
        "https" => Some(443),
        "http" => Some(80),
        _ => None,
    }
}

fn public_authority(public_origin: Option<&str>) -> Option<String> {
    let public = public_origin?;
    let default_port = public_origin_default_port(public)?;
    let uri = public.parse::<axum::http::Uri>().ok()?;
    Some(normalize_authority(uri.authority()?.as_str(), default_port))
}

pub(crate) fn request_host_matches_public(
    request_host: Option<&str>,
    public_origin: Option<&str>,
) -> bool {
    let Some(host) = request_host else {
        return false;
    };
    let Some(public_host) = public_authority(public_origin) else {
        return false;
    };
    let default_port = public_origin.and_then(public_origin_default_port).unwrap_or(443);
    normalize_authority(host, default_port) == public_host
}

fn is_allowed_origin(
    origin: &str,
    request_host: Option<&str>,
    actual_port: u16,
    allow_lan_access: bool,
    public_origin: Option<&str>,
) -> bool {
    // A request on the configured public Host accepts ONLY the configured public
    // Origin — this must precede the Tauri WebView allowlist.
    if request_host_matches_public(request_host, public_origin) {
        return public_origin
            .is_some_and(|public| normalize_origin(origin) == normalize_origin(public));
    }

    // Tauri WebView 内嵌源（macOS/Linux: tauri://localhost；Windows WebView2: http(s)://tauri.localhost）
    if origin.eq_ignore_ascii_case("tauri://localhost")
        || origin.eq_ignore_ascii_case("http://tauri.localhost")
        || origin.eq_ignore_ascii_case("https://tauri.localhost")
    {
        return true;
    }

    let Ok(uri) = origin.parse::<axum::http::Uri>() else {
        return false;
    };
    let Some(scheme) = uri.scheme_str() else {
        return false;
    };
    if !matches!(scheme, "http" | "https") {
        return false;
    }
    let Some(authority) = uri.authority() else {
        return false;
    };
    let origin_host = authority.host();
    if origin_host.is_empty() {
        return false;
    }
    if uri.query().is_some() || !matches!(uri.path(), "" | "/") {
        return false;
    }

    let origin_port = uri
        .port_u16()
        .unwrap_or(if scheme == "https" { 443 } else { 80 });
    let is_dev_vite_port = cfg!(debug_assertions) && scheme == "http" && origin_port == 1420;
    let port_matches = (actual_port > 0 && origin_port == actual_port) || is_dev_vite_port;

    if is_loopback_host(origin_host) {
        return port_matches;
    }

    if allow_lan_access && port_matches && is_lan_host(origin_host) {
        let Some(host_header) = request_host else {
            return false;
        };
        if authority.as_str().eq_ignore_ascii_case(host_header) {
            return true;
        }
        if is_dev_vite_port {
            return host_header
                .parse::<axum::http::uri::Authority>()
                .ok()
                .is_some_and(|backend| origin_host.eq_ignore_ascii_case(backend.host()));
        }
    }

    false
}

fn is_allowed_origin_value(
    origin: &HeaderValue,
    headers: &HeaderMap,
    actual_port: u16,
    allow_lan_access: bool,
    public_origin: Option<&str>,
) -> bool {
    let Ok(origin_str) = origin.to_str() else {
        return false;
    };
    let request_host = headers.get(header::HOST).and_then(|v| v.to_str().ok());
    is_allowed_origin(origin_str, request_host, actual_port, allow_lan_access, public_origin)
}

fn is_api_request_origin_allowed(
    method: &Method,
    headers: &HeaderMap,
    actual_port: u16,
    allow_lan_access: bool,
    public_origin: Option<&str>,
) -> bool {
    if let Some(origin) = headers.get(header::ORIGIN) {
        return is_allowed_origin_value(origin, headers, actual_port, allow_lan_access, public_origin);
    }

    // 拦截不带 Origin 的跨站状态变更请求（例如浏览器 simple POST / 表单 CSRF）
    let is_state_changing = matches!(
        *method,
        Method::POST | Method::PUT | Method::DELETE | Method::PATCH
    );
    // 公网 Host 的写请求必须携带匹配的 Origin；同源无 Origin GET（如心跳）保持兼容。
    if is_state_changing && request_host_matches_public(headers.get(header::HOST).and_then(|v| v.to_str().ok()), public_origin) {
        return false;
    }
    if is_state_changing {
        if let Some(fetch_site) = headers.get("sec-fetch-site").and_then(|v| v.to_str().ok()) {
            if fetch_site.eq_ignore_ascii_case("cross-site") {
                return false;
            }
        }
    }

    true
}

async fn enforce_api_origin(
    State(state): State<WebState>,
    req: Request,
    next: Next,
) -> axum::response::Response {
    let headers = req.headers();
    let host = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<axum::http::uri::Authority>().ok());
    let public_origin = state.public_origin.as_deref();
    let valid_host = host.as_ref().is_some_and(|h| {
        (is_loopback_host(h.host()) || (state.allow_lan_access && is_lan_host(h.host())))
            && h.port_u16().unwrap_or(80) == state.actual_port
    }) || request_host_matches_public(host.as_ref().map(|h| h.as_str()), public_origin);
    // Fetch Metadata checks always stay active for local/LAN and public requests alike.
    if !valid_host
        || headers
            .get("sec-fetch-site")
            .is_some_and(|v| v == "cross-site" || v == "same-site")
        || !is_api_request_origin_allowed(
            req.method(),
            req.headers(),
            state.actual_port,
            state.allow_lan_access,
            public_origin,
        )
    {
        return (
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({ "error": "拒绝来自未授权来源的跨域请求" })),
        )
            .into_response();
    }
    next.run(req).await
}

/// Each route table generates its router and the anonymous-request test cases together.
///
/// `for Host`: what a page may ask for wherever it is open, in the desktop app too (`inside`). Its handlers get what both have. They
/// are not told which window asks, and they answer in JSON or with nothing.
/// `for WebState`: what only a browser asks for. A handler that needs its pairing, or anything else of the web service, compiles
/// nowhere else.
/// What nobody may do from another computer is named in `session::require` besides.
macro_rules! protected_routes {
    ($visibility:vis fn $name:ident, $endpoints:ident for $state:ty; $($method:ident $path:literal => $handler:path),+ $(,)?) => {
        $visibility fn $name()->Router<$state>{
            Router::new()$(.route($path,axum::routing::$method($handler)))+
        }
        #[cfg(test)]
        $visibility const $endpoints:&[(&str,&str)]=&[$((stringify!($method),$path)),+];
    };
}
mod inside;
mod obsyc;
pub use inside::{Host, Inside};
protected_routes! {
    fn business_routes, ENDPOINTS for Host;
    get "/aggregator/status" => aggregator::aggregator_status,
    post "/aggregator/cache/clear" => aggregator::aggregator_clear,
    get "/runs" => project::history,
    get "/account-state" => account::get_account_state,
    get "/scan-report" => account::read_scan_report,
    get "/album-sync" => account::read_album_sync,
    get "/bag-scan" => account::read_bag_scan,
    get "/living-icons" => living_icons::get_status,
    post "/living-icons/download" => living_icons::start,
    post "/living-icons/stop" => living_icons::cancel,
    get "/redeem-codes" => account::get_redeem_codes_state,
    post "/redeem-codes/status" => account::set_redeem_code_status,
    get "/fertilizer-timer" => account::get_fertilizer_timer,
    post "/fertilizer-timer/clear" => account::clear_fertilizer_timer,
    get "/account-record" => account::get_account_record,
    post "/account-record" => account::update_account_record,
    get "/fishing-stats" => account::get_fishing_stats,
    post "/fishing-stats/clear" => account::clear_fishing_stats,
    post "/fishing/flick-calibration/reset" => account::reset_flick_calibration,
    post "/fishing/cast-aim-calibration/reset" => account::reset_cast_aim_calibration,
    post "/neighbor-stats/update" => account::update_neighbor_stats,
    get "/neighbor-stats" => account::get_neighbor_stats,
    get "/harvest-stats" => account::get_harvest_stats,
    post "/harvest-stats/clear" => account::clear_harvest_stats,
    post "/stats-accounts/delete" => account::delete_stats_account,
    post "/notifications/qq/botkey/poll" => notifications::botkey_poll,
    post "/notifications/qq/botkey/cancel" => notifications::botkey_cancel,
    get "/diagnostics/integrity" => diagnostics::integrity,
    post "/diagnostics/integrity/recheck" => diagnostics::recheck_integrity,
    get "/credentials" => credentials::status,
    get "/config/backups" => project::backups,
    post "/config/backups" => project::backup,
    post "/config/export" => project::export,
    get "/system/locked" => diagnostics::locked,
    get "/system/directml-adapters" => diagnostics::directml_adapters,
    post "/system/inference-benchmark" => diagnostics::inference_benchmark,
    get "/music/bugu-tunes/songs" => music_library::get_bugu_tunes_songs,
    post "/obsyc/save-draw" => diagnostics::draw,
    get "/logs" => logs::get_all_logs,
    get "/feedback-nodes" => logs::feedback_nodes,
    get "/system/is-elevated" => handle_is_elevated,
}
// A browser alone asks for these. They belong to its pairing, or the desktop does the same by a command of its own.
protected_routes! {
    fn browser_routes, BROWSER_ENDPOINTS for WebState;
    post "/aggregator/prepare" => aggregator::aggregator_prepare,
    post "/aggregator/fetch" => aggregator::aggregator_fetch,
    get "/aggregator/icon" => aggregator::aggregator_icon,
    post "/aggregator/mutate" => aggregator::aggregator_mutate,
    post "/preflight" => project::preflight,
    get "/interface" => project::get_interface,
    get "/notifications/history" => notifications::history,
    post "/notifications/test" => notifications::test,
    post "/notifications/qq/start" => notifications::start,
    post "/notifications/qq/poll" => notifications::poll,
    post "/notifications/qq/botkey/start" => notifications::botkey_start,
    post "/storage/usage" => diagnostics::usage,
    post "/storage/cleanup" => diagnostics::cleanup,
    post "/storage/logs" => diagnostics::logs,
    get "/updates" => updates::check,
    post "/updates/proxy" => updates::proxy,
    post "/updates/install" => updates::install,
    post "/credentials/set" => credentials::set,
    post "/credentials/remove" => credentials::remove,
    get "/config" => project::get_config,
    put "/config" => project::put_config,
    post "/config" => project::put_config,
    post "/background-image" => assets::upload,
    get "/background-image" => assets::get_background_image,
    get "/ws" => socket::ws_upgrade,
    post "/logs/:id" => logs::push_log,
    delete "/logs/:id" => logs::clear_instance_logs,
    get "/heartbeat" => session::browser_heartbeat,
    get "/assets/project" => assets::project_asset,
    get "/sessions" => session::list,
    post "/sessions/revoke" => session::revoke,
    delete "/session" => session::logout,
}

/// The method and the address of each line in the four tables.
#[cfg(test)]
fn every_endpoint() -> Vec<(&'static str, &'static str)> {
    [ENDPOINTS, BROWSER_ENDPOINTS, obsyc::ENDPOINTS, obsyc::BROWSER_ENDPOINTS].concat()
}

/// Normalize before CORS so all origin checks see the same authority.
async fn normalize_host(mut request: Request, next: Next) -> axum::response::Response {
    let mut hosts = request.headers().get_all(header::HOST).iter();
    let host = hosts.next();
    if hosts.next().is_some() {
        return StatusCode::BAD_REQUEST.into_response();
    }
    if let Some(authority) = request.uri().authority() {
        let Ok(value) = HeaderValue::from_str(authority.as_str()) else {
            return StatusCode::BAD_REQUEST.into_response();
        };
        if host.is_some_and(|h| !h.as_bytes().eq_ignore_ascii_case(value.as_bytes())) {
            return StatusCode::BAD_REQUEST.into_response();
        }
        request.headers_mut().insert(header::HOST, value);
    }
    next.run(request).await
}

/// Build the application independently of listener ownership.
fn router(state: WebState) -> Router {
    let actual_port = state.actual_port;
    let allow_lan_access = state.allow_lan_access;
    let public_origin = state.public_origin.clone();
    let api_routes = inside::for_both(state.host())
        .merge(browser_routes())
        .merge(obsyc::browser_routes())
        .fallback(|| async { StatusCode::NOT_FOUND })
        .layer(middleware::from_fn_with_state(
            state.clone(),
            session::require,
        ))
        .route("/session/pair", post(session::login))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            enforce_api_origin,
        ))
        .with_state(state);

    // 主路由：API + 静态前端页面
    let mut app: Router = Router::new().nest("/api", api_routes);

    // dev 构建：反向代理到 Vite dev server，实现实时 HMR
    #[cfg(debug_assertions)]
    {
        log::info!(
            "Web server [dev]: proxying frontend to Vite dev server at {}",
            frontend::VITE_DEV_URL
        );
        app = app.fallback(frontend::serve_vite_proxy);
    }

    // release 构建：优先从基础目录（默认 exe 同目录，可被无头宿主 --base-dir 覆盖）的 dist/
    // 提供前端页面（方便热更新前端），否则使用编译时内嵌的前端资源
    #[cfg(not(debug_assertions))]
    {
        let external_dist = obsyc_storage::get_exe_directory()
            .ok()
            .map(|dir| dir.join("dist"))
            .filter(|dir| dir.exists());

        if let Some(dist_dir) = external_dist {
            log::info!("Web server: serving static files from {:?}", dist_dir);
            app = app.fallback_service(
                tower_http::services::ServeDir::new(&dist_dir)
                    .append_index_html_on_directories(true)
                    .fallback(tower_http::services::ServeFile::new(
                        dist_dir.join("index.html"),
                    )),
            );
        } else {
            log::info!("Web server: serving embedded frontend assets");
            app = app.fallback(frontend::serve_embedded);
        }
    }

    // 仅允许 Tauri WebView、本机同端口（及 debug 模式 Vite 1420）和开启局域网访问时的私网同端口来源。
    let cors = CorsLayer::new()
        .allow_origin(AllowOrigin::predicate(move |origin, parts| {
            is_allowed_origin_value(origin, &parts.headers, actual_port, allow_lan_access,
                public_origin.as_deref())
        }))
        .allow_methods([Method::GET, Method::POST, Method::PUT, Method::DELETE])
        .allow_headers([header::CONTENT_TYPE, header::ACCEPT, header::AUTHORIZATION]);

    app.layer(cors).layer(middleware::from_fn(normalize_host))
}

/// GET /api/system/is-elevated
/// 返回当前进程是否以管理员权限运行
async fn handle_is_elevated() -> impl IntoResponse {
    Json(serde_json::json!({
        "elevated": obsyc_core::is_elevated(),
    }))
    .into_response()
}

#[cfg(all(test, windows))]
mod listener_lifecycle_tests {
    use super::*;

    #[test]
    fn bound_listener_is_not_inherited_by_spawned_child_process() {
        use std::os::windows::io::AsRawSocket;
        use std::process::{Command, Stdio};
        use windows::Win32::Foundation::{GetHandleInformation, HANDLE, HANDLE_FLAG_INHERIT};

        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("build tokio runtime");

        let (port, mut child) = rt.block_on(async {
            let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
            let listener = bind_non_inheritable_listener(addr).expect("bind listener");
            let port = listener.local_addr().expect("local addr").port();

            let mut listener_flags: u32 = 0;
            unsafe {
                GetHandleInformation(
                    HANDLE(listener.as_raw_socket() as *mut std::ffi::c_void),
                    &mut listener_flags,
                )
                .expect("GetHandleInformation on listener");
            }
            assert_eq!(
                listener_flags & HANDLE_FLAG_INHERIT.0,
                0,
                "listening socket must not be inheritable"
            );

            // Also verify an accepted socket inherits non-inheritability.
            let client_fut = tokio::net::TcpStream::connect((Ipv4Addr::LOCALHOST, port));
            let accept_fut = listener.accept();
            let (client_res, accept_res) = tokio::join!(client_fut, accept_fut);
            let _client = client_res.expect("connect to listener");
            let (server_stream, _) = accept_res.expect("accept client");
            let mut accepted_flags: u32 = 0;
            unsafe {
                GetHandleInformation(
                    HANDLE(server_stream.as_raw_socket() as *mut std::ffi::c_void),
                    &mut accepted_flags,
                )
                .expect("GetHandleInformation on accepted socket");
            }
            assert_eq!(
                accepted_flags & HANDLE_FLAG_INHERIT.0,
                0,
                "accepted socket must not be inheritable"
            );
            drop(server_stream);
            drop(_client);

            // Spawn a child with piped stdio (forces bInheritHandles = TRUE on Windows)
            // while the listener is open, then drop the listener while the child is alive.
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            let child = Command::new("cmd.exe")
                .args(["/c", "ping -n 6 127.0.0.1 >nul"])
                .creation_flags(CREATE_NO_WINDOW)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn child process");

            drop(listener);
            (port, child)
        });

        // While the child process is still running, the exact same port must be immediately
        // re-bindable. If the child had inherited the socket handle, this bind would fail
        // with AddrInUse.
        let rebind_result = rt.block_on(async {
            bind_non_inheritable_listener(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port))
        });

        let _ = child.kill();
        let _ = child.wait();

        assert!(
            rebind_result.is_ok(),
            "port {} stayed occupied while child process was alive: {:?}",
            port,
            rebind_result.err()
        );
    }
}

#[cfg(test)]
mod security_hardening_tests {
    use super::*;

    #[test]
    fn origin_allowlist_accepts_tauri_and_loopback_and_rejects_external() {
        for origin in [
            "tauri://localhost",
            "http://tauri.localhost",
            "https://tauri.localhost",
            "http://127.0.0.1:12701",
            "http://localhost:12701",
            "http://[::1]:12701",
        ] {
            assert!(
                is_allowed_origin(origin, Some("127.0.0.1:12701"), 12701, false, None),
                "expected allowed origin: {}",
                origin
            );
        }

        for origin in [
            "https://evil.example",
            "http://evil.example:12701",
            "http://localhost.evil:12701",
            "http://127.0.0.1:9999",
            "null",
            "file://",
            "javascript:alert(1)",
            "http://192.168.1.20:12701",
        ] {
            assert!(
                !is_allowed_origin(origin, Some("127.0.0.1:12701"), 12701, false, None),
                "expected rejected origin: {}",
                origin
            );
        }
    }

    #[test]
    fn origin_allowlist_lan_access_requires_opt_in_and_private_host() {
        assert!(!is_allowed_origin(
            "http://192.168.1.50:12701",
            Some("192.168.1.50:12701"),
            12701,
            false,
            None
        ));
        assert!(is_allowed_origin(
            "http://192.168.1.50:12701",
            Some("192.168.1.50:12701"),
            12701,
            true,
            None
        ));
        assert!(is_allowed_origin(
            "http://100.88.12.3:12701",
            Some("100.88.12.3:12701"),
            12701,
            true,
            None
        ));
        // Mismatched Host header or public IP / public domain must still be rejected
        assert!(!is_allowed_origin(
            "http://192.168.1.50:12701",
            Some("192.168.1.99:12701"),
            12701,
            true,
            None
        ));
        assert!(!is_allowed_origin(
            "http://8.8.8.8:12701",
            Some("8.8.8.8:12701"),
            12701,
            true,
            None
        ));
        assert!(!is_allowed_origin(
            "https://evil.example:12701",
            Some("evil.example:12701"),
            12701,
            true,
            None
        ));
    }

    #[test]
    fn public_origin_allows_reverse_proxy_and_still_rejects_others() {
        let public = Some("https://obsyc.example.com");
        assert!(is_allowed_origin(
            "https://obsyc.example.com",
            Some("obsyc.example.com"),
            12701,
            false,
            public
        ));
        assert!(!is_allowed_origin(
            "https://evil.example",
            Some("evil.example"),
            12701,
            false,
            public
        ));
        assert!(!is_allowed_origin(
            "https://obsyc.example.com.evil",
            Some("obsyc.example.com.evil"),
            12701,
            false,
            public
        ));
        // Loopback still works when public origin is configured
        assert!(is_allowed_origin(
            "http://127.0.0.1:12701",
            Some("127.0.0.1:12701"),
            12701,
            false,
            public
        ));
        // The public origin must never be accepted on a local/LAN Host.
        assert!(!is_allowed_origin(
            "https://obsyc.example.com",
            Some("127.0.0.1:12701"),
            12701,
            false,
            public
        ));
        assert!(!is_allowed_origin(
            "https://obsyc.example.com",
            Some("192.168.1.50:12701"),
            12701,
            true,
            public
        ));
        // A public Host must not accept a local/LAN Origin.
        assert!(!is_allowed_origin(
            "http://127.0.0.1:12701",
            Some("obsyc.example.com"),
            12701,
            false,
            public
        ));
        // Default :443 is normalized consistently between Host and Origin.
        assert!(is_allowed_origin(
            "https://obsyc.example.com",
            Some("obsyc.example.com:443"),
            12701,
            false,
            public
        ));
        assert!(is_allowed_origin(
            "https://obsyc.example.com:443",
            Some("obsyc.example.com"),
            12701,
            false,
            public
        ));
    }

    #[test]
    fn browser_origin_semantics_reject_trailing_dot_wildcards_ipv6_and_invalid_authority() {
        assert_eq!(normalize_authority("obsyc.example.com:443", 443), "obsyc.example.com");
        assert_eq!(normalize_authority("obsyc.example.com.:443", 443), "obsyc.example.com.");
        assert_eq!(normalize_authority("obsyc.example.com:8443", 443), "obsyc.example.com:8443");
        assert_eq!(normalize_authority("[2001:db8::1]:443", 443), "[2001:db8::1]");
        assert_eq!(normalize_authority("[2001:db8::1]:8443", 443), "[2001:db8::1]:8443");
        assert_eq!(normalize_authority("[::1]", 80), "[::1]");
        // Root dots are stripped only for special-purpose loopback classification.
        assert!(is_loopback_host("localhost."));
        assert!(is_loopback_host("LOCALHOST."));
        assert!(is_loopback_host("[::1]."));
        assert!(!is_loopback_host("obsyc.example.com."));

        let public = Some("https://obsyc.example.com");
        // Browsers treat a trailing-dot host as a distinct Origin.
        for (origin, host) in [
            ("https://obsyc.example.com.", "obsyc.example.com."),
            ("https://obsyc.example.com.", "obsyc.example.com"),
            ("https://obsyc.example.com", "obsyc.example.com."),
            ("https://obsyc.example.com:8443", "obsyc.example.com:8443"),
            ("http://obsyc.example.com:80", "obsyc.example.com"),
            ("https://*.example.com", "obsyc.example.com"),
            ("https://obsyc.example.com:99999", "obsyc.example.com"),
            ("https://obsyc.example.com/path", "obsyc.example.com"),
            ("https://user@obsyc.example.com", "obsyc.example.com"),
            ("https://[2001:db8::1]", "[2001:db8::1]"),
        ] {
            assert!(
                !is_allowed_origin(origin, Some(host), 12701, false, public),
                "should reject origin={origin} host={host}"
            );
        }

        // IPv6 public origin keeps literal brackets and normalizes only its default port.
        let ipv6_public = Some("https://[2001:db8::1]");
        assert!(request_host_matches_public(Some("[2001:db8::1]:443"), ipv6_public));
        assert!(!request_host_matches_public(Some("[2001:db8::1]:8443"), ipv6_public));
        assert!(!request_host_matches_public(Some("[2001:db8::2]"), ipv6_public));
        assert!(!request_host_matches_public(Some("invalid authority"), ipv6_public));
        assert!(is_allowed_origin(
            "https://[2001:db8::1]:443",
            Some("[2001:db8::1]"),
            12701,
            false,
            ipv6_public
        ));

        // Non-standard Origin values never normalize to a trusted origin.
        assert_eq!(normalize_origin("https://obsyc.example.com:443/"), "https://obsyc.example.com");
        assert_eq!(normalize_origin("HTTP://OBSYC.EXAMPLE.COM:80"), "http://obsyc.example.com");
        for malformed in [
            "",
            "null",
            "tauri://localhost",
            "https://obsyc.example.com/path",
            "https://obsyc.example.com?x=1",
            "https://user@obsyc.example.com",
            "https://*.example.com",
            "https://obsyc.example.com:99999",
            "https://bad authority",
        ] {
            assert_eq!(normalize_origin(malformed), "", "should reject origin={malformed}");
        }
    }

    #[test]
    fn api_origin_guard_blocks_cross_site_simple_post_without_origin() {
        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, "127.0.0.1:12701".parse().unwrap());
        headers.insert("sec-fetch-site", "cross-site".parse().unwrap());

        assert!(!is_api_request_origin_allowed(
            &Method::POST,
            &headers,
            12701,
            false,
            None
        ));
        assert!(!is_api_request_origin_allowed(
            &Method::PUT,
            &headers,
            12701,
            false,
            None
        ));
        // Non-CORS <img> GET from Tauri WebView without Origin stays compatible
        assert!(is_api_request_origin_allowed(
            &Method::GET,
            &headers,
            12701,
            false,
            None
        ));

        // Disallowed Origin on GET is still rejected
        headers.insert(header::ORIGIN, "https://evil.example".parse().unwrap());
        assert!(!is_api_request_origin_allowed(
            &Method::GET,
            &headers,
            12701,
            false,
            None
        ));
    }

    /// Whoever writes a script or another client looks there (`HOST_API.md`).
    #[test]
    fn the_document_names_every_address_and_no_other() {
        use std::collections::BTreeSet;
        let is_address = |code: &&str| ["GET /", "PUT /", "POST /", "DELETE /"].iter().any(|start| code.starts_with(start));
        let document = include_str!("../../../HOST_API.md").split('`').skip(1).step_by(2);
        let told: BTreeSet<String> = document.filter(is_address).map(str::to_owned).collect();
        let there = every_endpoint().into_iter().map(|(method, path)| format!("{} {path}", method.to_uppercase()));
        let there = there.chain(["POST /session/pair".to_owned()]).collect();
        let one_sided: Vec<_> = told.symmetric_difference(&there).collect();
        assert!(one_sided.is_empty(), "only in HOST_API.md, or only in the tables of routes: {one_sided:?}");
    }
}

#![forbid(unsafe_code)]

/// 检测当前 URL 对应的系统代理（优先读取 Windows Internet Settings，其次环境变量）。
///
/// 对 localhost / 127.0.0.1 等本地地址提前返回 `None`，
/// 避免本地服务请求被注册表或环境变量劫持。
pub(crate) fn detect_system_proxy_for_url(target_url: &str) -> Option<String> {
    let parsed = reqwest::Url::parse(target_url).ok()?;
    let scheme = parsed.scheme();
    let host = parsed.host_str()?.to_ascii_lowercase();

    // 本地地址不走任何代理，避免请求被注册表或环境变量劫持。
    if is_local_host(&host) {
        return None;
    }

    #[cfg(windows)]
    if let Some(proxy) = detect_windows_registry_proxy(scheme, &host) {
        return Some(proxy);
    }

    detect_env_proxy(scheme, &host)
}

#[cfg(windows)]
fn detect_windows_registry_proxy(scheme: &str, host: &str) -> Option<String> {
    use winsafe::co::{KEY, REG_OPTION};
    use winsafe::{RegistryValue, HKEY};

    let key = HKEY::CURRENT_USER
        .RegOpenKeyEx(
            Some(r"Software\Microsoft\Windows\CurrentVersion\Internet Settings"),
            REG_OPTION::NoValue,
            KEY::QUERY_VALUE,
        )
        .ok()?;

    let enabled = matches!(
        key.RegQueryValueEx(Some("ProxyEnable")),
        Ok(RegistryValue::Dword(v)) if v != 0
    );
    if !enabled {
        return None;
    }

    let proxy_server = match key.RegQueryValueEx(Some("ProxyServer")) {
        Ok(RegistryValue::Sz(s)) | Ok(RegistryValue::ExpandSz(s)) => s,
        _ => return None,
    };

    if let Ok(RegistryValue::Sz(override_list)) | Ok(RegistryValue::ExpandSz(override_list)) =
        key.RegQueryValueEx(Some("ProxyOverride"))
    {
        if host_matches_proxy_override(host, &override_list) {
            return None;
        }
    }

    parse_windows_proxy_server(&proxy_server, scheme)
}

fn detect_env_proxy(scheme: &str, host: &str) -> Option<String> {
    let no_proxy = std::env::var("NO_PROXY")
        .or_else(|_| std::env::var("no_proxy"))
        .unwrap_or_default();
    if !no_proxy.is_empty() && host_matches_no_proxy(host, &no_proxy) {
        return None;
    }

    let keys: &[&str] = if scheme.eq_ignore_ascii_case("https") {
        &[
            "HTTPS_PROXY",
            "https_proxy",
            "ALL_PROXY",
            "all_proxy",
            "HTTP_PROXY",
            "http_proxy",
        ]
    } else {
        &["HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"]
    };

    for key in keys {
        if let Ok(value) = std::env::var(key) {
            if let Some(normalized) = normalize_proxy_url(&value, false) {
                return Some(normalized);
            }
        }
    }
    None
}

#[cfg(any(windows, test))]
pub(super) fn parse_windows_proxy_server(raw: &str, scheme: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    if trimmed.contains('=') {
        let mut http_proxy = None;
        let mut https_proxy = None;
        let mut socks_proxy = None;

        for entry in trimmed.split(';') {
            let entry = entry.trim();
            let Some((proto, addr)) = entry.split_once('=') else {
                continue;
            };
            let proto = proto.trim().to_ascii_lowercase();
            let addr = addr.trim();
            if addr.is_empty() {
                continue;
            }
            match proto.as_str() {
                // WinINET `https=127.0.0.1:7890` means an HTTP CONNECT proxy for HTTPS traffic.
                "https" => https_proxy = normalize_proxy_url(addr, false),
                "http" => http_proxy = normalize_proxy_url(addr, false),
                "socks" | "socks5" => socks_proxy = normalize_proxy_url(addr, true),
                _ => {}
            }
        }

        if scheme.eq_ignore_ascii_case("https") {
            https_proxy.or(http_proxy).or(socks_proxy)
        } else {
            http_proxy.or(socks_proxy)
        }
    } else {
        normalize_proxy_url(trimmed, false)
    }
}

fn normalize_proxy_url(raw: &str, default_socks: bool) -> Option<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return None;
    }
    let normalized = if let Some(rest) = trimmed.strip_prefix("socks://") {
        format!("socks5h://{rest}")
    } else if let Some(rest) = trimmed.strip_prefix("socks5://") {
        format!("socks5h://{rest}")
    } else if trimmed.contains("://") {
        trimmed.to_string()
    } else if default_socks {
        format!("socks5h://{trimmed}")
    } else {
        format!("http://{trimmed}")
    };

    reqwest::Proxy::all(&normalized).ok()?;
    Some(normalized)
}

fn wildcard_matches(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None, 0usize);

    while ti < t.len() {
        if pi < p.len() && p[pi].eq_ignore_ascii_case(&t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_p = Some(pi);
            pi += 1;
            star_t = ti;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

fn is_local_host(host: &str) -> bool {
    !host.contains('.')
        || host.eq_ignore_ascii_case("localhost")
        || host == "127.0.0.1"
        || host == "::1"
        || host == "[::1]"
}

pub(super) fn host_matches_proxy_override(host: &str, override_list: &str) -> bool {
    let host_clean = host.trim_matches(|c| c == '[' || c == ']');
    for raw_rule in override_list.split([';', ',']) {
        let rule = raw_rule.trim();
        if rule.is_empty() {
            continue;
        }
        if rule.eq_ignore_ascii_case("<local>") {
            if is_local_host(host_clean) {
                return true;
            }
            continue;
        }
        // Strip optional scheme and port from override entry.
        let without_scheme = rule.split_once("://").map(|(_, rest)| rest).unwrap_or(rule);
        let pattern = without_scheme
            .split('/')
            .next()
            .unwrap_or(without_scheme)
            .split(':')
            .next()
            .unwrap_or(without_scheme)
            .trim();
        if pattern.is_empty() {
            continue;
        }
        if pattern.contains('*') {
            if wildcard_matches(pattern, host_clean) {
                return true;
            }
        } else {
            let trimmed = pattern.trim_start_matches('.');
            if host_clean.eq_ignore_ascii_case(trimmed)
                || host_clean
                    .to_ascii_lowercase()
                    .ends_with(&format!(".{}", trimmed.to_ascii_lowercase()))
            {
                return true;
            }
        }
    }
    false
}

pub(super) fn host_matches_no_proxy(host: &str, no_proxy: &str) -> bool {
    if no_proxy.split([',', ';']).any(|rule| rule.trim() == "*") {
        return true;
    }
    host_matches_proxy_override(host, no_proxy)
}

pub(crate) fn describe_proxy(proxy: &str) -> String {
    match reqwest::Url::parse(proxy) {
        Ok(parsed) => {
            let host = parsed.host_str().unwrap_or("");
            match parsed.port() {
                Some(port) => format!("{}://{}:{}", parsed.scheme(), host, port),
                None => format!("{}://{}", parsed.scheme(), host),
            }
        }
        Err(_) => "proxy".to_string(),
    }
}

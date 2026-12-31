//! All Webhooks use the checked addresses, including locally approved ones.
use super::{DeliveryCode, Failure};
use std::{
    net::{IpAddr, SocketAddr, ToSocketAddrs},
    sync::{Arc, LazyLock},
    time::Duration,
};
use tokio::sync::Semaphore;

const MAX_CONCURRENT_DNS_LOOKUPS: usize = 16;
const DNS_LOOKUP_TIMEOUT: Duration = Duration::from_secs(5);
static DNS_LOOKUP_SEMAPHORE: LazyLock<Arc<Semaphore>> =
    LazyLock::new(|| Arc::new(Semaphore::new(MAX_CONCURRENT_DNS_LOOKUPS)));

pub(super) async fn connection(
    url: &reqwest::Url,
    private_access: bool,
) -> Result<reqwest::ClientBuilder, Failure> {
    // URL parsing has normalized numeric hosts. Parse IP literals directly
    // to avoid unnecessary blocking DNS threads while still pinning the checked addresses.
    let host = url.host_str().ok_or_else(invalid_destination)?;
    let name = host.trim_matches(['[', ']']);
    let addresses = if let Ok(ip) = name.parse::<IpAddr>() {
        vec![SocketAddr::new(ip, 0)]
    } else {
        let owned = name.to_owned();
        resolve_bounded(
            &DNS_LOOKUP_SEMAPHORE,
            DNS_LOOKUP_TIMEOUT,
            move || (owned, 0).to_socket_addrs().map(Iterator::collect),
        )
        .await?
    };
    check_addresses(&addresses, private_access)?;
    Ok(direct_connection(host, &addresses))
}

/// Bound concurrent blocking DNS lookups process-wide. The permit stays held
/// inside the spawned task until the OS lookup returns, so timed-out queries
/// cannot accumulate unbounded blocking threads.
async fn resolve_bounded<F>(
    semaphore: &Arc<Semaphore>,
    timeout: Duration,
    lookup: F,
) -> Result<Vec<SocketAddr>, Failure>
where
    F: FnOnce() -> std::io::Result<Vec<SocketAddr>> + Send + 'static,
{
    let deadline = tokio::time::Instant::now() + timeout;
    let permit = tokio::time::timeout_at(deadline, Arc::clone(semaphore).acquire_owned())
        .await
        .map_err(|_| invalid_destination())?
        .map_err(|_| invalid_destination())?;
    let handle = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        lookup()
    });
    tokio::time::timeout_at(deadline, handle)
        .await
        .map_err(|_| invalid_destination())?
        .map_err(|_| invalid_destination())?
        .map_err(|_| invalid_destination())
}

fn invalid_destination() -> Failure {
    (
        DeliveryCode::InvalidUrl,
        "Webhook 地址无法解析或不在允许范围内".into(),
    )
}

fn check_addresses(addresses: &[SocketAddr], private_access: bool) -> Result<(), Failure> {
    if addresses.is_empty() {
        return Err(invalid_destination());
    }
    let mut needs_consent = false;
    for address in addresses {
        let ip = address.ip().to_canonical();
        if public_ip(ip) {
            continue;
        }
        let local = match ip {
            IpAddr::V4(v4) => {
                v4.is_loopback()
                    || v4.is_private()
                    // RFC 6598 CGNAT / Tailscale overlay space requires explicit local approval.
                    || matches!(v4.octets(), [100, 64..=99 | 101..=127, ..])
            }
            // The EC2 metadata endpoint is itself a ULA.
            IpAddr::V6(v6) => {
                v6.is_loopback()
                    || (v6.is_unique_local()
                        && v6.segments() != [0xfd00, 0xec2, 0, 0, 0, 0, 0, 0x254])
            }
        };
        if !local {
            return Err(invalid_destination());
        }
        needs_consent = true;
    }
    if needs_consent && !private_access {
        return Err((
            DeliveryCode::PrivateWebhookDenied,
            "此 Webhook 需要本机内网授权".into(),
        ));
    }
    Ok(())
}

pub(super) fn direct_connection(host: &str, addresses: &[SocketAddr]) -> reqwest::ClientBuilder {
    // Keep the URL for Host and TLS. Neither the connector nor a system proxy
    // may perform a second lookup after the address check.
    reqwest::Client::builder()
        .no_proxy()
        .resolve_to_addrs(host, addresses)
}

// Conservative subset of global unicast. Exclude special-purpose networks
// (IANA IPv4/IPv6 registries), transition prefixes and Azure's platform VIP.
fn public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            !v4.is_private()
                && !v4.is_loopback()
                && !v4.is_link_local()
                && !v4.is_documentation()
                && !matches!(
                    v4.octets(),
                    [0 | 224..=255, ..]
                        | [100, 64..=127, ..]
                        | [168, 63, 129, 16]
                        | [192, 0, 0, _]
                        | [192, 88, 99, _]
                        | [198, 18 | 19, ..]
                )
        }
        IpAddr::V6(v6) => {
            let [first, second, ..] = v6.segments();
            matches!(first, 0x2000..=0x3fff)
                && !matches!(
                    (first, second),
                    (0x2001, 0..=0x1ff | 0xdb8) | (0x2002, _) | (0x3fff, 0..=0xfff)
                )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{submission::delivery_client, NotificationOperation};

    #[test]
    fn reject_empty_or_mixed_dns_answers() {
        let public = [
            "1.1.1.1:0".parse().unwrap(),
            "[2606:4700:4700::1111]:0".parse().unwrap(),
        ];
        assert!(check_addresses(&public, false).is_ok());
        assert!(check_addresses(&[], true).is_err());
        let local = "127.0.0.1:0".parse().unwrap();
        let blocked = "169.254.169.254:0".parse().unwrap();
        for answers in [[local, blocked], [blocked, local]] {
            assert!(matches!(
                check_addresses(&answers, false),
                Err((DeliveryCode::InvalidUrl, _))
            ));
        }
        for address in [
            "0.0.0.0",
            "100.64.0.1",
            "168.63.129.16",
            "192.0.2.1",
            "198.18.0.1",
            "224.0.0.1",
            "255.255.255.255",
            "::",
            "::ffff:127.0.0.1",
            "64:ff9b::1",
            "2001:db8::1",
            "2002::1",
            "3fff::1",
            "fd00::1",
            "fe80::1",
            "ff02::1",
        ] {
            let private = SocketAddr::new(address.parse().unwrap(), 0);
            assert!(
                check_addresses(&[public[0], private], false).is_err(),
                "{address}"
            );
        }
    }

    #[tokio::test]
    async fn private_cgnat_and_metadata_urls_enforce_approval_and_hard_blocks() {
        for host in [
            "10.1.2.3",
            "172.16.0.1",
            "192.168.1.1",
            "100.64.0.1",
            "100.127.255.254",
            "[::ffff:100.64.0.1]",
            "[fd00::1]",
        ] {
            let url = reqwest::Url::parse(&format!("https://{host}/")).unwrap();
            assert!(
                matches!(
                    connection(&url, false).await,
                    Err((DeliveryCode::PrivateWebhookDenied, _))
                ),
                "expected PrivateWebhookDenied for {host}"
            );
            assert!(
                connection(&url, true).await.is_ok(),
                "expected approval to allow {host}"
            );
        }
        for host in [
            "100.100.100.200",
            "[::ffff:100.100.100.200]",
            "169.254.169.254",
            "168.63.129.16",
            "[fd00:ec2::254]",
            "[fe80::1]",
            "0.0.0.0",
            "[::]",
        ] {
            let url = reqwest::Url::parse(&format!("https://{host}/")).unwrap();
            for approved in [false, true] {
                assert!(
                    matches!(
                        connection(&url, approved).await,
                        Err((DeliveryCode::InvalidUrl, _))
                    ),
                    "expected hard InvalidUrl block for {host} (approved={approved})"
                );
            }
        }
    }

    #[test]
    fn blocking_lookup_retains_permit_after_runtime_shutdown() {
        let permits = Arc::new(Semaphore::new(1));
        let (started, ready) = tokio::sync::oneshot::channel();
        let (release, wait) = std::sync::mpsc::channel();
        let runtime = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
        runtime.block_on(async {
            let lookup = resolve_bounded(&permits, DNS_LOOKUP_TIMEOUT, move || {
                started.send(()).unwrap();
                wait.recv().unwrap();
                Ok(Vec::new())
            });
            tokio::select! {
                _ = lookup => panic!("blocked lookup returned early"),
                result = ready => result.unwrap(),
            }
        });
        runtime.shutdown_background();
        assert_eq!(permits.available_permits(), 0);
        release.send(()).unwrap();
        let next = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
        let addresses = next.block_on(resolve_bounded(&permits, DNS_LOOKUP_TIMEOUT, || {
            Ok(vec!["1.1.1.1:0".parse().unwrap()])
        })).unwrap();
        assert_eq!(addresses.len(), 1);
        assert_eq!(permits.available_permits(), 1);
    }

    #[tokio::test]
    async fn pinned_connection_keeps_host_and_never_follows_redirects() {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
        use tokio::net::TcpListener;

        // Inject the fixture only at the connector boundary. A fresh DNS
        // lookup cannot reach this listener via the reserved .invalid name.
        let host = "webhook.invalid";
        let origin = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = origin.local_addr().unwrap();
        let sink = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = delivery_client(
            direct_connection(host, &[SocketAddr::new(addr.ip(), 0)]),
            NotificationOperation::CustomWebhook,
        )
        .unwrap();
        for status in [204, 307, 308] {
            let reply = async {
                let (mut socket, _) = origin.accept().await.unwrap();
                let mut lines = BufReader::new(&mut socket).lines();
                let mut authority = None;
                while let Some(line) = lines.next_line().await.unwrap() {
                    if line.is_empty() {
                        break;
                    }
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("host: ") {
                        authority = Some(value.to_owned());
                    }
                }
                assert_eq!(authority.unwrap(), format!("{host}:{}", addr.port()));
                let response = format!(
                    "HTTP/1.1 {status} Fixture\r\nLocation: http://{}/next\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
                    sink.local_addr().unwrap()
                );
                socket.write_all(response.as_bytes()).await.unwrap();
            };
            let post = async {
                let response = client
                    .post(format!("http://{host}:{}/", addr.port()))
                    .send()
                    .await
                    .unwrap();
                assert_eq!(response.status().as_u16(), status);
            };
            tokio::select! {
                _ = sink.accept() => panic!("redirect reached a second destination"),
                _ = async { tokio::join!(post, reply); } => {}
            }
        }
    }
}

//! Host-owned listener and shutdown.
use super::*;
use std::io;
use tokio::{net::TcpListener, task::JoinHandle};

/// Listen preferences before resolving host-specific policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebSettings {
    /// Desktop opt-in or daemon default.
    pub enabled: bool,
    /// Preferred nonzero port.
    pub port: u16,
    /// Requested network scope.
    pub allow_lan: bool,
    /// Optional trusted public origin behind a reverse proxy / tunnel.
    pub public_origin: Option<String>,
}

/// Normalize a configured public origin to the exact `Origin` header form (`scheme://host[:port]`).
pub fn parse_public_origin(raw: &str) -> Option<String> {
    let raw = raw.trim();
    if raw.is_empty() {
        return None;
    }
    let url = reqwest::Url::parse(raw).ok()?;
    if !matches!(url.scheme(), "http" | "https")
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.path() != "/"
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return None;
    }
    let origin = url.origin().ascii_serialization();
    (origin != "null").then_some(origin)
}

impl WebSettings {
    /// Parse preferences shared by both hosts.
    pub fn desktop(config: &serde_json::Value) -> Self {
        let settings = &config["settings"];
        Self {
            enabled: settings["webServerEnabled"].as_bool().unwrap_or(false),
            port: settings["webServerPort"]
                .as_u64()
                .and_then(|v| u16::try_from(v).ok())
                .filter(|&v| v != 0)
                .unwrap_or(DEFAULT_PORT),
            allow_lan: settings["allowLanHttp"].as_bool().unwrap_or(false),
            public_origin: settings["publicOrigin"]
                .as_str()
                .and_then(parse_public_origin),
        }
    }
}

/// A bound listener with a fully configured application.
pub struct WebServer {
    restart: Arc<tokio::sync::Notify>,
    pub(super) sessions: Arc<session::Sessions>,
    pub(super) listener: TcpListener,
    pub(super) router: Router,
    pub(super) address: SocketAddr,
}

impl WebServer {
    /// A successful return guarantees the port was acquired.
    pub async fn bind(
        settings: WebSettings,
        fallback: bool,
        app_config: Arc<AppConfigState>,
        maa_state: Arc<MaaState>,
        events: Arc<EventBus>,
        aggregator: Arc<AggregatorState>,
    ) -> io::Result<Self> {
        if !settings.enabled || settings.port == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "disabled listener or zero port",
            ));
        }
        let ip = if settings.allow_lan {
            Ipv4Addr::UNSPECIFIED
        } else {
            Ipv4Addr::LOCALHOST
        };
        let mut port = settings.port;
        let end = if fallback {
            port.saturating_add(MAX_PORT_ATTEMPTS - 1)
        } else {
            port
        };
        let listener = loop {
            match bind_non_inheritable_listener(SocketAddr::from((ip, port))) {
                Ok(listener) => break listener,
                Err(e) if e.kind() == io::ErrorKind::AddrInUse && port < end => port += 1,
                Err(e) => return Err(io::Error::new(e.kind(), format!("bind {ip}:{port}: {e}"))),
            }
        };
        let address = listener.local_addr()?;
        let sessions_path = app_config.data().join("config/web-devices.json");
        let sessions = Arc::new(
            tokio::task::spawn_blocking(move || session::Sessions::open(sessions_path))
                .await
                .map_err(io::Error::other)??,
        );
        let restart = Arc::new(tokio::sync::Notify::new());
        let router = router(WebState {
            restart: restart.clone(),
            sessions: sessions.clone(),
            app_config,
            maa_state,
            events,
            aggregator,
            actual_port: address.port(),
            allow_lan_access: settings.allow_lan,
            public_origin: settings.public_origin.clone().or_else(|| {
                std::env::var("MAAPETIT_PUBLIC_ORIGIN")
                    .ok()
                    .and_then(|v| parse_public_origin(&v))
            }),
        });
        log::info!("Web server listening on {address}");
        Ok(Self {
            restart,
            sessions,
            listener,
            router,
            address,
        })
    }

    /// Start the server on the current runtime.
    pub fn spawn(self) -> ServerHandle {
        let address = self.address;
        let task = tokio::spawn(async move {
            axum::serve(
                self.listener,
                self.router
                    .into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await
        });
        ServerHandle {
            restart: self.restart,
            address,
            task,
            sessions: self.sessions,
        }
    }
}

/// Owns the serving task. Dropping the handle stops accepting requests.
pub struct ServerHandle {
    restart: Arc<tokio::sync::Notify>,
    sessions: Arc<session::Sessions>,
    /// Actual bound address, including fallback.
    address: SocketAddr,
    /// Serving task retained until joined.
    task: JoinHandle<io::Result<()>>,
}
impl ServerHandle {
    /// A successful host-controlled installation requests an orderly relaunch.
    pub fn restart_requested(&self) -> impl std::future::Future<Output = ()> + Send + 'static {
        let restart = self.restart.clone();
        async move { restart.notified().await }
    }
    /// List connected clients without their authentication credentials.
    pub fn sessions(&self) -> super::SessionSnapshot {
        self.sessions.list(None)
    }
    /// Disconnect a device by its public identifier.
    pub fn revoke(&self, id: &str) -> io::Result<()> {
        self.sessions.revoke(id)
    }
    /// Show only through local IPC or the controlling terminal.
    pub fn pair(&self) -> String {
        self.sessions.issue()
    }
    /// Rotate after redemption or expiry without blocking the serving task.
    pub async fn serve_terminal(&mut self, mut display: impl FnMut(String)) -> io::Result<()> {
        let port = self.address.port();
        eprintln!("MaaPetit Web: http://127.0.0.1:{port}/");
        if self.address.ip().is_unspecified() {
            for address in web_server_info(self.listener()).lan_addresses {
                eprintln!(
                    "MaaPetit LAN: http://{}:{port}/ ({})",
                    address.ip, address.name
                );
            }
        }
        loop {
            display(self.pair());
            tokio::select! {
                result=&mut self.task=>return result.map_err(io::Error::other)?,
                ()=self.sessions.wait_redeemed()=>{},
                ()=tokio::time::sleep(std::time::Duration::from_secs(600))=>{},
            }
        }
    }
    /// Only report an active listener.
    pub fn listener(&self) -> Option<(u16, bool)> {
        (!self.task.is_finished())
            .then_some((self.address.port(), self.address.ip().is_unspecified()))
    }
    /// Release the socket before the host restarts.
    pub async fn stop(mut self) -> io::Result<()> {
        self.sessions.close();
        self.task.abort();
        match (&mut self.task).await {
            Err(err) if err.is_cancelled() => Ok(()),
            Err(err) => Err(io::Error::other(err)),
            Ok(result) => result,
        }
    }
}
impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.sessions.close();
        self.task.abort();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn desktop_requires_explicit_http_consent_after_upgrade() {
        let mut config = serde_json::json!({"settings": {
            "webServerEnabled": true,
            "allowLanAccess": true
        }});
        assert!(!WebSettings::desktop(&config).allow_lan);
        config["settings"]["allowLanHttp"] = true.into();
        assert!(WebSettings::desktop(&config).allow_lan);
    }

    #[test]
    fn desktop_reads_and_normalizes_public_origin() {
        let config = serde_json::json!({"settings": {
            "publicOrigin": "  https://maa.example.com:443/  "
        }});
        assert_eq!(
            WebSettings::desktop(&config).public_origin.as_deref(),
            Some("https://maa.example.com")
        );
    }

    #[test]
    fn parse_public_origin_rejects_invalid_values() {
        for raw in [
            "",
            "maa.example.com",
            "ftp://maa.example.com",
            "https://maa.example.com/path",
            "https://maa.example.com?x=1",
            "https://user@maa.example.com",
            "https://",
        ] {
            assert_eq!(parse_public_origin(raw), None, "should reject: {raw}");
        }
        assert_eq!(
            parse_public_origin("http://127.0.0.1:8443").as_deref(),
            Some("http://127.0.0.1:8443")
        );
    }

    #[tokio::test]
    async fn lifecycle_shutdown_releases_listener_immediately() {
        let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, 0));
        let listener = bind_non_inheritable_listener(addr).unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = WebServer {
            restart: Arc::default(),
            listener,
            router: Router::new(),
            address: addr,
            sessions: Arc::default(),
        }
        .spawn();
        assert!(bind_non_inheritable_listener(addr).is_err());
        handle.stop().await.unwrap();
        bind_non_inheritable_listener(addr).unwrap();
    }
}

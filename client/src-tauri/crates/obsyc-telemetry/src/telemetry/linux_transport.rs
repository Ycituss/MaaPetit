use sentry::transports::ReqwestHttpTransportOptions;
use sentry::{ClientOptions, Transport, TransportFactory, TransportOptions};
use sentry_reqwest::{Client, Proxy};
use std::sync::Arc;

/// Sentry 0.49 的默认传输在系统根证书不可用时会对 build() 的错误直接 panic。
/// 在绑定进程级 Hub 前构造客户端，使初始化失败时仍能继续启动并允许后续重试。
pub(super) fn prepare(options: ClientOptions) -> Result<ClientOptions, sentry_reqwest::Error> {
    // 沿用 SDK 的代理环境变量优先级、HTTPS 回退规则和忽略无效代理的行为。
    let defaults = sentry::apply_defaults(ClientOptions::new().default_integrations(false));
    // 始终保留证书校验，系统根证书不可用时让构建返回错误。
    let mut builder = Client::builder();
    if let Some(proxy) = defaults
        .http_proxy
        .as_deref()
        .and_then(|url| Proxy::http(url).ok())
    {
        builder = builder.proxy(proxy);
    }
    if let Some(proxy) = defaults
        .https_proxy
        .as_deref()
        .and_then(|url| Proxy::https(url).ok())
    {
        builder = builder.proxy(proxy);
    }
    Ok(options.transport(HttpTransport(builder.build()?)))
}

struct HttpTransport(Client);

impl TransportFactory for HttpTransport {
    fn create_transport_with_options(&self, options: TransportOptions) -> Arc<dyn Transport> {
        let transport = ReqwestHttpTransportOptions::from(options)
            .with_client(self.0.clone())
            .build();
        Arc::new(transport)
    }
}

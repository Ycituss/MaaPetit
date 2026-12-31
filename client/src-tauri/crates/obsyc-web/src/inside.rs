//! The way in for the pages of the desktop app. They ask at the same addresses as a browser, with no network in between, for all
//! that is on the lists for both (`business_routes`, and `routes` in `obsyc/`). So something new is a line there and its handler, and
//! has one name. What a list `for WebState` has only a browser asks for, and the desktop has a command of its own: it may do
//! more, such as start any program, or needs it in another form.
//!
//! These pages are part of the program, so nobody has to be let in here. This way must then be open to nobody else. `ask` puts who
//! asks into each request, as a value that only this module can make, and without it nothing is answered (`from_a_page_of_ours`).
//! What comes over a network is text, and no text becomes such a value.
use axum::{
    body::{to_bytes, Body},
    extract::DefaultBodyLimit,
    response::Response,
};
use serde_json::Value;
use tower::ServiceExt;

use super::*;

/// What a handler works with, whoever asks.
#[derive(Clone)]
pub struct Host {
    pub aggregator: Arc<AggregatorState>,
    pub app_config: Arc<AppConfigState>,
    pub obsyc_state: Arc<ObsycState>,
    pub events: Arc<EventBus>,
}

impl WebState {
    pub(super) fn host(&self) -> Host {
        Host {
            aggregator: self.aggregator.clone(),
            app_config: self.app_config.clone(),
            obsyc_state: self.obsyc_state.clone(),
            events: self.events.clone(),
        }
    }
}

/// All that both ask for. The web service puts its own checks before it.
pub(super) fn for_both<S: Clone + Send + Sync + 'static>(host: Host) -> Router<S> {
    business_routes().merge(obsyc::routes()).with_state(host)
}

/// A page of the desktop app asks. Tauri says which window it is in, not the page.
#[derive(Clone)]
struct Desktop {
    window: String,
}

pub struct Inside(Router);

impl Inside {
    pub fn new(host: Host) -> Self {
        // A command takes arguments of any length, so this does too
        let routes = for_both(host).layer(DefaultBodyLimit::disable());
        Self(routes.layer(middleware::from_fn(from_a_page_of_ours)))
    }

    /// What a browser gets at this address, in JSON, or the words for why there is nothing.
    pub async fn ask(&self, window: &str, method: &str, address: &str, body: Option<Value>) -> Result<String, String> {
        let request = Request::builder()
            .method(method)
            .uri(address)
            .header(header::CONTENT_TYPE, "application/json")
            .extension(Desktop { window: window.to_owned() })
            .body(body.map_or_else(Body::empty, |body| body.to_string().into()))
            .map_err(|error| error.to_string())?;
        let (parts, body) = self.0.clone().oneshot(request).await.unwrap_or_else(|never| match never {}).into_parts();
        let body = to_bytes(body, usize::MAX).await.map_err(|error| error.to_string())?;
        let text = String::from_utf8_lossy(&body).into_owned();
        if parts.status.is_success() {
            return Ok(if text.is_empty() { "null".into() } else { text });
        }
        if let Some(Reason(reason)) = parts.extensions.get() {
            return Err(reason.clone());
        }
        // Some handlers tell a browser the reason as `{"error": …}`, those of the market as an object with a `message`
        let told: Value = serde_json::from_str(&text).unwrap_or_default();
        let reason = [&told["error"], &told["error"]["message"]].into_iter().find_map(Value::as_str);
        Err(match reason.unwrap_or(&text) {
            "" => format!("{method} {address}: {}", parts.status),
            reason => reason.to_owned(),
        })
    }
}

/// Without `Desktop` there is no answer, whatever else the request says of itself.
async fn from_a_page_of_ours(request: Request, next: Next) -> Response {
    let Some(Desktop { window }) = request.extensions().get().cloned() else {
        return StatusCode::FORBIDDEN.into_response();
    };
    let asked = format!("{} {}", request.method(), request.uri().path()); // what stands behind the `?` may be the player's
    let answer = next.run(request).await;
    if !answer.status().is_success() {
        log::debug!("Window {window}: {asked} failed ({})", answer.status());
    }
    answer
}

/// A failure of which a browser gets the status alone, for the words may name a file of this computer. The desktop shows them.
pub(super) struct Withheld(StatusCode, String);

/// `.map_err(withheld(StatusCode::NOT_FOUND))`
pub(super) fn withheld<E: ToString>(status: StatusCode) -> impl Fn(E) -> Withheld {
    move |reason| Withheld(status, reason.to_string())
}

/// Goes along with an answer as far as `ask`. A network carries the status, the headers and the body, and nothing else.
#[derive(Clone)]
struct Reason(String);

impl IntoResponse for Withheld {
    fn into_response(self) -> Response {
        let Self(status, reason) = self;
        let mut answer = status.into_response();
        answer.extensions_mut().insert(Reason(reason));
        answer
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;

    fn host(data: &std::path::Path) -> Host {
        Host {
            aggregator: Arc::new(AggregatorState::new(None).unwrap()),
            app_config: Arc::new(AppConfigState::open(data, data)),
            obsyc_state: Arc::default(),
            events: Arc::new(EventBus::new(16)),
        }
    }

    /// What a browser is told that has been let in.
    async fn browser(host: &Host, method: &str, address: &str, body: &Value) -> (u16, String) {
        let request = Request::builder().method(method).uri(address).header(header::CONTENT_TYPE, "application/json");
        let request = request.body(Body::from(if body.is_null() { String::new() } else { body.to_string() })).unwrap();
        let answer = for_both::<()>(host.clone()).oneshot(request).await.unwrap();
        let status = answer.status().as_u16();
        (status, String::from_utf8(to_bytes(answer.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap())
    }

    /// The shared cases (`cases.rs`) have what goes right.
    #[tokio::test]
    async fn the_desktop_shows_why_something_failed_and_a_browser_hears_no_more_than_the_status() {
        let folder = tempfile::tempdir().unwrap();
        let data = folder.path();
        std::fs::create_dir(data.join("config")).unwrap();
        std::fs::write(data.join("config/runs.json"), "[").unwrap();
        let host = host(data);
        let (obsyc, config) = (&host.obsyc_state, &host.app_config);
        let inside = Inside::new(host.clone());
        // The words are those of the function that failed, as the desktop has always shown them.
        for (method, address, body, status, reason) in [
            ("GET", "/runs", Value::Null, 500, obsyc_app::history::records(data).err().unwrap().to_string()),
            ("POST", "/config/export", json!({ "backup": "gone" }), 404, config.export_config(Some("gone")).unwrap_err().to_string()),
            ("POST", "/obsyc/save-draw", json!({ "enabled": true }), 409, obsyc.library.set_save_draw(true).unwrap_err()),
            ("DELETE", "/obsyc/instances/gone/resource", Value::Null, 409, obsyc_obsyc::destroy_resource(obsyc, "gone", None).unwrap_err()),
        ] {
            assert_eq!(browser(&host, method, address, &body).await, (status, String::new()), "{address}");
            assert_eq!(inside.ask("main", method, address, Some(body)).await, Err(reason), "{address}");
        }
        // These a browser is told as well, each in the form it was released with, and the desktop hears the words alone.
        let mode = json!({ "mode": "sea", "confirmed": true });
        let place = json!({ "x": 1, "y": 1 });
        let market = json!({ "endpoint": "gone" });
        for (method, address, body, status, reason) in [
            ("POST", "/fishing/flick-calibration/reset", &mode, 400, obsyc_obsyc::reset_flick_calibration(obsyc, "sea", true).unwrap_err()),
            ("GET", "/obsyc/devices", &Value::Null, 500, find_adb_devices(obsyc.clone()).await.unwrap_err()),
            ("POST", "/obsyc/instances/gone/click", &place, 500, obsyc_obsyc::post_click(obsyc, "gone", 1, 1).unwrap_err()),
            ("POST", "/aggregator/cache/clear", &market, 400, host.aggregator.clear(Some("gone".into())).await.unwrap_err().message),
        ] {
            let (said, told) = browser(&host, method, address, body).await;
            assert!(said == status && told.contains(&reason), "{address}: {said} {told}");
            assert_eq!(inside.ask("main", method, address, Some(body.clone())).await, Err(reason), "{address}");
        }
        assert_eq!(inside.ask("main", "POST", "/living-icons/stop", None).await, Ok("null".into()));
        // Only a browser has this one
        assert_eq!(inside.ask("main", "GET", "/sessions", None).await, Err("GET /sessions: 404 Not Found".into()));
    }

    /// Everything a request can say of itself to look like a page of the desktop app.
    const FORGED: &[(&str, &str)] = &[
        ("origin", "tauri://localhost"),
        ("referer", "http://tauri.localhost/"),
        ("user-agent", "Tauri/2.11.6"),
        ("tauri-callback", "1"),
        ("tauri-error", "2"),
        ("tauri-invoke-key", "1"),
        ("desktop", r#"{"window":"main"}"#),
        ("x-desktop-window", "main"),
        ("forwarded", "for=127.0.0.1;host=localhost"),
        ("x-forwarded-for", "127.0.0.1"),
        ("x-real-ip", "127.0.0.1"),
        ("sec-fetch-site", "same-origin"),
        ("authorization", "Bearer main"),
        ("cookie", "obsyc_session=main; window=main"),
    ];

    /// Puts it on the network of this computer.
    async fn serve(listener: tokio::net::TcpListener, service: Router) {
        let service = service.into_make_service_with_connect_info::<SocketAddr>();
        tokio::spawn(async move { axum::serve(listener, service).await });
    }

    #[tokio::test]
    async fn nothing_that_comes_over_a_network_passes_for_the_desktop() {
        let folder = tempfile::tempdir().unwrap();
        let host = host(folder.path());
        let listen = || tokio::net::TcpListener::bind("127.0.0.1:0");
        let (web, by_mistake) = (listen().await.unwrap(), listen().await.unwrap());
        let (actual_port, inside) = (web.local_addr().unwrap().port(), by_mistake.local_addr().unwrap().port());
        let sessions = Arc::new(session::Sessions::default());
        let reason = host.obsyc_state.library.set_save_draw(true).unwrap_err();
        let service = router(WebState {
            restart: Arc::default(),
            sessions: sessions.clone(),
            aggregator: host.aggregator.clone(),
            app_config: host.app_config.clone(),
            obsyc_state: host.obsyc_state.clone(),
            events: host.events.clone(),
            actual_port,
            allow_lan_access: true,
            public_origin: None,
            public_origin_source: "none",
        });
        serve(web, service).await;
        // And what only the desktop's pages are to reach, as if somebody had opened it to the network.
        serve(by_mistake, Inside::new(host).0).await;
        let web = format!("http://127.0.0.1:{actual_port}/api");
        let client = || reqwest::Client::builder().no_proxy();
        for client in [client().build().unwrap(), client().http2_prior_knowledge().build().unwrap()] {
            for (method, path) in every_endpoint() {
                let address = path.replace(":id", "test").replace(":task_id", "42").replace(":hold_id", "42");
                for way in [web.clone(), format!("http://127.0.0.1:{inside}")] {
                    let url = format!("{way}{address}?window=main&desktop=true");
                    let as_sent = method.to_uppercase().parse().unwrap();
                    let mut request = client.request(as_sent, url).body(r#"{"window":"main","desktop":true}"#);
                    for (name, value) in FORGED {
                        request = request.header(*name, *value);
                    }
                    let status = request.send().await.unwrap().status();
                    assert!([StatusCode::UNAUTHORIZED, StatusCode::FORBIDDEN].contains(&status), "{status} {method} {way}{path}");
                }
            }
        }
        // One who was let in gets no further with it. This is all he hears of a failure.
        let pair = client().build().unwrap().post(format!("{web}/session/pair")).header("content-type", "application/json");
        let paired = pair.body(json!(sessions.issue()).to_string()).send().await.unwrap();
        let cookie = paired.headers()["set-cookie"].to_str().unwrap().split(';').next().unwrap();
        let mut sent = format!("POST /api/obsyc/save-draw HTTP/1.1\r\nhost: 127.0.0.1:{actual_port}\r\ncookie: {cookie}\r\n");
        for (name, value) in FORGED.iter().filter(|(name, _)| !["origin", "authorization", "cookie"].contains(name)) {
            sent += &format!("{name}: {value}\r\n");
        }
        sent += "content-type: application/json\r\ncontent-length: 16\r\nconnection: close\r\n\r\n{\"enabled\":true}";
        let mut wire = tokio::net::TcpStream::connect(("127.0.0.1", actual_port)).await.unwrap();
        wire.write_all(sent.as_bytes()).await.unwrap();
        let mut heard = String::new();
        wire.read_to_string(&mut heard).await.unwrap();
        assert!(heard.starts_with("HTTP/1.1 409 Conflict\r\n") && heard.ends_with("\r\n\r\n") && !heard.contains(&reason), "{heard}");
    }
}

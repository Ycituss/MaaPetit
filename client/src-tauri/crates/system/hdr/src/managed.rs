//! 跨平台统一控制器句柄：默认零开销包装原生 `Controller`，Windows HDR 代理启用时持有 `HdrControllerHandle`。

use obsyc_framework::agent_client::AgentClient;
use obsyc_framework::buffer::ObsycImageBuffer;
use obsyc_framework::common::{ObsycId, ObsycStatus};
use obsyc_framework::controller::Controller;
use obsyc_framework::resource::Resource;
use obsyc_framework::sys;
use obsyc_framework::tasker::Tasker;
use std::ops::{Deref, DerefMut};
#[cfg(any(windows, target_os = "macos"))]
use std::sync::Arc;

/// 按字段声明顺序析构的 RAII 组合守卫：`handle` 声明在前、`_controller` 声明在后，
/// Rust 保证 `handle`（C++ `Tasker` / `AgentClient`）严格先于最后一个 `ManagedController` 释放。
#[derive(Clone)]
struct ControllerBound<H, G = ManagedController> {
    handle: H,
    _controller: G,
}

/// 绑定了 `ManagedController` 生命周期守卫的 `Tasker`，杜绝 `HdrCustomController` UAF。
#[derive(Clone)]
pub struct BoundTasker(ControllerBound<Tasker>);

impl BoundTasker {
    pub fn new(tasker: Tasker, controller: ManagedController) -> Self {
        Self(ControllerBound {
            handle: tasker,
            _controller: controller,
        })
    }

    pub fn inner(&self) -> &Tasker {
        &self.0.handle
    }
}

impl Deref for BoundTasker {
    type Target = Tasker;

    fn deref(&self) -> &Self::Target {
        &self.0.handle
    }
}

/// 绑定了 `ManagedController` 生命周期守卫的 `AgentClient`，杜绝 sink 持有悬空控制器指针。
pub struct BoundAgentClient(ControllerBound<AgentClient>);

impl BoundAgentClient {
    pub fn new(client: AgentClient, controller: ManagedController) -> Self {
        Self(ControllerBound {
            handle: client,
            _controller: controller,
        })
    }
}

impl Deref for BoundAgentClient {
    type Target = AgentClient;

    fn deref(&self) -> &Self::Target {
        &self.0.handle
    }
}

impl DerefMut for BoundAgentClient {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0.handle
    }
}

#[derive(Clone)]
pub enum ManagedController {
    Native(Controller),
    #[cfg(windows)]
    HdrCustom(Arc<crate::HdrControllerHandle>),
    #[cfg(target_os = "macos")]
    MacOSCustom(Arc<crate::MacOSStreamControllerHandle>),
}

impl From<Controller> for ManagedController {
    fn from(ctrl: Controller) -> Self {
        Self::Native(ctrl)
    }
}

impl ManagedController {
    pub fn connected(&self) -> bool {
        match self {
            Self::Native(c) => c.connected(),
            #[cfg(windows)]
            Self::HdrCustom(h) => h.connected(),
            #[cfg(target_os = "macos")]
            Self::MacOSCustom(h) => h.connected(),
        }
    }

    pub fn post_connection(&self) -> Result<ObsycId, String> {
        match self {
            Self::Native(c) => c.post_connection().map_err(|e| e.to_string()),
            #[cfg(windows)]
            Self::HdrCustom(h) => h.post_connection(),
            #[cfg(target_os = "macos")]
            Self::MacOSCustom(h) => h.post_connection(),
        }
    }

    pub fn wait(&self, id: ObsycId) -> ObsycStatus {
        match self {
            Self::Native(c) => c.wait(id),
            #[cfg(windows)]
            Self::HdrCustom(h) => h.wait(id),
            #[cfg(target_os = "macos")]
            Self::MacOSCustom(h) => h.wait(id),
        }
    }

    pub fn post_click(&self, x: i32, y: i32) -> Result<ObsycId, String> {
        match self {
            Self::Native(c) => c.post_click(x, y).map_err(|e| e.to_string()),
            #[cfg(windows)]
            Self::HdrCustom(h) => h.post_click(x, y),
            #[cfg(target_os = "macos")]
            Self::MacOSCustom(h) => h.post_click(x, y),
        }
    }

    pub fn post_screencap(&self) -> Result<ObsycId, String> {
        match self {
            Self::Native(c) => c.post_screencap().map_err(|e| e.to_string()),
            #[cfg(windows)]
            Self::HdrCustom(h) => h.post_screencap(),
            #[cfg(target_os = "macos")]
            Self::MacOSCustom(h) => h.post_screencap(),
        }
    }

    pub fn cached_image(&self) -> Result<ObsycImageBuffer, String> {
        match self {
            Self::Native(c) => c.cached_image().map_err(|e| e.to_string()),
            #[cfg(windows)]
            Self::HdrCustom(h) => h.cached_image(),
            #[cfg(target_os = "macos")]
            Self::MacOSCustom(h) => h.cached_image(),
        }
    }

    pub fn set_screenshot_target_short_side(&self, short_side: i32) -> Result<(), String> {
        match self {
            Self::Native(c) => c
                .set_screenshot_target_short_side(short_side)
                .map_err(|e| e.to_string()),
            #[cfg(windows)]
            Self::HdrCustom(h) => h.set_screenshot_target_short_side(short_side),
            #[cfg(target_os = "macos")]
            Self::MacOSCustom(h) => h.set_screenshot_target_short_side(short_side),
        }
    }

    pub fn add_sink<F>(&self, callback: F) -> Result<sys::ObsycSinkId, String>
    where
        F: Fn(&str, &str) + Send + Sync + 'static,
    {
        match self {
            Self::Native(c) => c.add_sink(callback).map_err(|e| e.to_string()),
            #[cfg(windows)]
            Self::HdrCustom(h) => h.add_sink(callback),
            #[cfg(target_os = "macos")]
            Self::MacOSCustom(h) => h.add_sink(callback),
        }
    }

    pub fn bind_tasker(&self, tasker: &Tasker, resource: &Resource) -> Result<(), String> {
        match self {
            Self::Native(c) => tasker.bind(resource, c).map_err(|e| e.to_string()),
            #[cfg(windows)]
            Self::HdrCustom(h) => h.bind_tasker(tasker, resource),
            #[cfg(target_os = "macos")]
            Self::MacOSCustom(h) => h.bind_tasker(tasker, resource),
        }
    }

    pub fn register_agent_sinks(
        &self,
        client: &mut AgentClient,
        resource: Resource,
        tasker: Tasker,
    ) -> Result<(), String> {
        match self {
            Self::Native(c) => client
                .register_sinks(resource, c.clone(), tasker)
                .map_err(|e| e.to_string()),
            #[cfg(windows)]
            Self::HdrCustom(h) => h.register_agent_sinks(client, resource, tasker),
            #[cfg(target_os = "macos")]
            Self::MacOSCustom(h) => h.register_agent_sinks(client, resource, tasker),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ControllerBound;
    use std::sync::{Arc, Mutex};

    struct DropRecorder {
        label: &'static str,
        log: Arc<Mutex<Vec<&'static str>>>,
    }

    impl Drop for DropRecorder {
        fn drop(&mut self) {
            self.log.lock().unwrap().push(self.label);
        }
    }

    #[test]
    fn controller_bound_drops_cpp_handle_before_controller() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let ctrl = Arc::new(DropRecorder {
            label: "controller",
            log: Arc::clone(&log),
        });
        let bound_tasker = ControllerBound {
            handle: DropRecorder {
                label: "tasker",
                log: Arc::clone(&log),
            },
            _controller: Arc::clone(&ctrl),
        };
        let bound_agent = ControllerBound {
            handle: DropRecorder {
                label: "agent_client",
                log: Arc::clone(&log),
            },
            _controller: Arc::clone(&ctrl),
        };

        // 模拟 update_instance_controller 先替换并丢弃实例持有的外部控制器引用。
        drop(ctrl);
        assert!(log.lock().unwrap().is_empty(), "Tasker/Agent 仍存活时不得提前释放控制器");

        drop(bound_tasker);
        assert_eq!(*log.lock().unwrap(), vec!["tasker"]);

        drop(bound_agent);
        assert_eq!(*log.lock().unwrap(), vec!["tasker", "agent_client", "controller"]);
    }
}

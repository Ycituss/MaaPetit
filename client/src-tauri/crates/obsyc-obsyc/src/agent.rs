//! Ownership and shutdown of a single SDK client and its child.
use obsyc_hdr::BoundAgentClient;
use std::{
    thread,
    time::{Duration, Instant},
};

/// Every spawned process has an owner, even during a failed or cancelled handshake.
pub(crate) struct Process(std::process::Child);

impl Process {
    pub(crate) fn attach(
        mut child: std::process::Child,
    ) -> (
        Self,
        Option<std::process::ChildStdout>,
        Option<std::process::ChildStderr>,
    ) {
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        (Self(child), stdout, stderr)
    }

    pub(crate) fn status(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        self.0.try_wait()
    }

    /// Terminate the child process immediately without detaching its SDK client.
    /// Used on forced-stop timeouts so the IPC peer closes and `ObsycTasker` unwinds
    /// before `AgentClient::disconnect` / `Destroy` runs.
    pub(crate) fn kill_now(&mut self) {
        if !matches!(self.0.try_wait(), Ok(Some(_))) {
            let _ = self.0.kill();
        }
    }

    /// Native connect blocks. Keep a cancellation path to the child before it can
    /// be published in the instance, without calling SDK methods concurrently.
    pub(crate) fn handshake<T>(
        &mut self,
        stop: &crate::StopSignal,
        connect: impl FnOnce() -> T,
    ) -> T {
        thread::scope(|scope| {
            let (done, receiver) = std::sync::mpsc::channel::<()>();
            scope.spawn(move || {
                while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) =
                    receiver.recv_timeout(Duration::from_millis(100))
                {
                    if stop.requested() {
                        let _ = self.0.kill();
                        break;
                    }
                }
            });
            let result = connect();
            drop(done);
            result
        })
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        if !matches!(self.0.try_wait(), Ok(Some(_))) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

struct Client(BoundAgentClient);

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.0.disconnect();
    }
}

/// Drop the SDK client before its process, including on partial startup failure.
pub(crate) struct Agent {
    client: Client,
    process: Process,
}

impl Agent {
    pub(crate) fn new(client: BoundAgentClient, process: Process) -> Self {
        Self {
            client: Client(client),
            process,
        }
    }

    pub(crate) fn kill_process(&mut self) {
        self.process.kill_now();
    }

    /// Shrink the SDK timeout before disconnecting when the child has already
    /// exited or been force-killed, avoiding a 60s wait on a dead IPC peer.
    pub(crate) fn shrink_timeout_if_dead(&mut self) {
        if matches!(self.process.0.try_wait(), Ok(Some(_))) {
            let _ = self.client.0.set_timeout(1_000);
        }
    }

    fn disconnect(mut self) -> Process {
        self.shrink_timeout_if_dead();
        drop(self.client);
        self.process
    }
}

/// All children share one grace period and participate in the host shutdown drain.
pub(crate) fn disconnect_agents(runs: &tokio_util::task::TaskTracker, agents: Vec<Agent>) {
    if agents.is_empty() {
        return;
    }
    let pending = runs.token();
    let mut children: Vec<_> = agents.into_iter().map(Agent::disconnect).collect();
    thread::spawn(move || {
        let _pending = pending;
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            children.retain_mut(|child| matches!(child.0.try_wait(), Ok(None)));
            if children.is_empty() {
                return;
            }
            thread::sleep(Duration::from_millis(100));
        }
        drop(children);
    });
}

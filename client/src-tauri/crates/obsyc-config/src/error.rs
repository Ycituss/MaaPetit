/// Domain failures safe for IPC and HTTP. Storage details stay in host logs.
#[derive(Debug, serde::Serialize)]
#[serde(tag = "kind", content = "detail", rename_all = "camelCase")]
pub enum CommitError {
    /// A newer generation was already committed.
    Conflict { actual: u64 },
    /// Malformed or unsupported change.
    Invalid(&'static str),
    /// The host could not persist the new snapshot.
    Persistence,
}

impl From<String> for CommitError {
    fn from(error: String) -> Self {
        log::error!("Config commit failed: {error}");
        Self::Persistence
    }
}
impl std::fmt::Display for CommitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(reason) => f.write_str(reason),
            Self::Conflict { actual } => write!(f, "配置已变更，请重新加载 (revision {actual})"),
            Self::Persistence => f.write_str("无法保存配置，请检查数据目录"),
        }
    }
}

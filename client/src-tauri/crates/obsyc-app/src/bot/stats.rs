//! On-demand fishing stats requests and delayed reply ownership.
use super::channel::{send_target_message, ReplyTarget};
use super::i18n::Lang;
use super::pending::{PendingTable, Rejected};
use super::{note, StatNotifier};
use obsyc_config::AppConfigState;
use std::sync::{Arc, LazyLock};
use std::time::Duration;

const STATS_PENDING_TTL: Duration = Duration::from_secs(60);
const STATS_PENDING_LIMIT: usize = 16;

static PENDING_STATS: LazyLock<PendingTable<ReplyTarget>> =
    LazyLock::new(|| PendingTable::new(STATS_PENDING_LIMIT, STATS_PENDING_TTL));

/// The caller has already parsed the command and checked the switch/binding.
/// A full queue, a failed event and a timeout each have a distinct reply.
pub async fn request_stats(
    config: Arc<AppConfigState>,
    kind: &'static str,
    target: ReplyTarget,
    on_stats: &StatNotifier,
) {
    let timeout = match PENDING_STATS.enqueue(target.clone(), |_| false, |id| on_stats(kind, id)) {
        Ok(timeout) => timeout,
        Err(err) => {
            note(&format!("stats request rejected: {err:?}"));
            let lang = Lang::from_config(&config);
            let text = if err == Rejected::Full {
                lang.stats_queue_full()
            } else {
                lang.stats_emit_failed()
            };
            if let Err(error) = send_target_message(&config, &target, text, None).await {
                note(&format!("stats request error reply dropped: {error}"));
            }
            return;
        }
    };
    tokio::spawn(async move {
        let Some(target) = timeout.wait().await else {
            return;
        };
        note(&format!("stats timeout kind={kind}"));
        let lang = Lang::from_config(&config);
        if let Err(error) = send_target_message(&config, &target, lang.stats_timeout(), None).await
        {
            note(&format!("stats timeout reply dropped: {error}"));
        }
    });
}

pub async fn complete_stats(
    config: &Arc<AppConfigState>,
    request_id: &str,
    plain: &str,
    markdown: Option<&str>,
) -> Result<(), String> {
    let target = PENDING_STATS.complete(request_id).ok_or("统计请求已过期")?;
    if let Err(error) = send_target_message(config, &target, plain, markdown).await {
        note(&format!("stats reply dropped: {error}"));
        return Err(error);
    }
    note("stats reply sent");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::FutureExt;

    #[tokio::test(start_paused = true)]
    async fn stats_capacity_and_finalizer_boundary() {
        let table = PendingTable::new(STATS_PENDING_LIMIT, STATS_PENDING_TTL);
        let mut ids = Vec::new();
        let mut timeouts = Vec::new();
        for value in 0..16 {
            let wait = table
                .enqueue(
                    value,
                    |_| false,
                    |id| {
                        ids.push(id);
                        true
                    },
                )
                .unwrap();
            timeouts.push(wait);
        }
        assert!(matches!(
            table.enqueue(17, |_| false, |_| unreachable!()),
            Err(Rejected::Full)
        ));
        tokio::time::advance(Duration::from_millis(59_999)).await;
        assert_eq!(table.complete(&ids[0]), Some(0));
        assert_eq!(table.complete(&ids[0]), None);
        assert_eq!(timeouts.remove(0).wait().now_or_never(), Some(None));
        let last = table
            .enqueue(
                16,
                |_| false,
                |id| {
                    ids.push(id);
                    true
                },
            )
            .unwrap();
        tokio::time::advance(Duration::from_millis(1)).await;
        for (i, wait) in timeouts.into_iter().enumerate() {
            assert_eq!(table.complete(&ids[i + 1]), None);
            assert_eq!(wait.wait().now_or_never(), Some(Some(i + 1)));
            assert_eq!(table.complete(&ids[i + 1]), None);
        }
        assert_eq!(table.complete(&ids[16]), Some(16));
        assert_eq!(last.wait().now_or_never(), Some(None));
    }
}

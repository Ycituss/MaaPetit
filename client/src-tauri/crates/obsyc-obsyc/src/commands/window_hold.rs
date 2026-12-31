//! 开始任务期间对游戏窗口的占用
//!
//! 开始任务要先连接窗口、加载资源，再提交任务，中间可能隔好几秒。桌面端空闲时会断开游戏窗口，
//! 所以开始任务的流程（桌面端和局域网 WebUI 用的是同一套前端代码）会先在后端登记占用，
//! 断开前由后端检查占用，避免把正在开始任务的实例断开。

use std::collections::HashMap;
use std::time::{Duration, Instant};


/// 占用的最长有效期：浏览器在开始任务途中关闭时没人释放占用，超时后自动作废。
const HOLD_MAX_AGE: Duration = Duration::from_secs(10 * 60);
/// 同时存在的占用上限，防止异常客户端无限登记。
const MAX_HOLDS: usize = 256;

#[derive(Default)]
pub struct WindowHolds {
    next_id: u64,
    holds: HashMap<u64, (String, Instant)>,
}

impl WindowHolds {
    fn prune(&mut self, now: Instant) {
        self.holds
            .retain(|_, (_, since)| now.saturating_duration_since(*since) < HOLD_MAX_AGE);
    }

    pub fn acquire(&mut self, instance_id: &str, now: Instant) -> Result<u64, String> {
        self.prune(now);
        if self.holds.len() >= MAX_HOLDS {
            return Err("Too many window holds".to_string());
        }
        self.next_id = self.next_id.wrapping_add(1);
        let hold_id = self.next_id;
        self.holds.insert(hold_id, (instance_id.to_string(), now));
        Ok(hold_id)
    }

    pub fn release(&mut self, hold_id: u64) {
        self.holds.remove(&hold_id);
    }

    pub fn is_held(&mut self, instance_id: &str, now: Instant) -> bool {
        self.prune(now);
        self.holds.values().any(|(id, _)| id == instance_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holds_are_counted_per_instance_until_released() {
        let mut holds = WindowHolds::default();
        let now = Instant::now();
        let first = holds.acquire("a", now).unwrap();
        let second = holds.acquire("a", now).unwrap();
        assert_ne!(first, second);
        assert!(holds.is_held("a", now));
        assert!(!holds.is_held("b", now));

        holds.release(first);
        assert!(holds.is_held("a", now));
        holds.release(second);
        assert!(!holds.is_held("a", now));

        // 重复释放不影响其他占用
        let third = holds.acquire("a", now).unwrap();
        holds.release(second);
        assert!(holds.is_held("a", now));
        holds.release(third);
        assert!(!holds.is_held("a", now));
    }

    #[test]
    fn stale_holds_expire() {
        let mut holds = WindowHolds::default();
        let start = Instant::now();
        holds.acquire("a", start).unwrap();
        assert!(holds.is_held("a", start + HOLD_MAX_AGE - Duration::from_secs(1)));
        assert!(!holds.is_held("a", start + HOLD_MAX_AGE));
    }

    #[test]
    fn hold_count_is_capped() {
        let mut holds = WindowHolds::default();
        let now = Instant::now();
        for _ in 0..MAX_HOLDS {
            holds.acquire("a", now).unwrap();
        }
        assert!(holds.acquire("a", now).is_err());
    }
}

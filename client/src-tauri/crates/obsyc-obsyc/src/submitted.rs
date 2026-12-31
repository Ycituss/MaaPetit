//! Freeze only reviewed, built-in identities at native submission. Never retain client labels.
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BuiltinTask {
    key: &'static str,
    entry: &'static str,
    zh: &'static str,
    en: &'static str,
}

const ORDINARY: &[BuiltinTask] = &[
    BuiltinTask {
        key: "start_game",
        entry: "Obsyc_StartGame",
        zh: "启动游戏",
        en: "Launch Game",
    },
    BuiltinTask {
        key: "claim_mail",
        entry: "Obsyc_ClaimMail",
        zh: "领取飞件箱",
        en: "Claim Mailbox",
    },
    BuiltinTask {
        key: "claim_events",
        entry: "Obsyc_ClaimEvents",
        zh: "活动中心签到与领奖",
        en: "Event Center Check-In & Rewards",
    },
    BuiltinTask {
        key: "claim_footprints",
        entry: "Obsyc_ClaimFootprints",
        zh: "领取络米足迹",
        en: "Claim Loomix Footprints",
    },
    BuiltinTask {
        key: "claim_encyclopedia",
        entry: "Obsyc_ClaimEncyclopedia",
        zh: "领取万象收藏",
        en: "Claim Omnidex Rewards",
    },
    BuiltinTask {
        key: "claim_bazaar_daily",
        entry: "Obsyc_ClaimBazaarDaily",
        zh: "星空街市 · 每日交游领奖",
        en: "Galactic Bazaar · Daily Social",
    },
    BuiltinTask {
        key: "open_meteors",
        entry: "Obsyc_OpenMeteors",
        zh: "自动打开流星",
        en: "Auto Open Meteors",
    },
    BuiltinTask {
        key: "auto_recovery",
        entry: "Obsyc_AutoRecovery",
        zh: "自动复位",
        en: "Auto-Recovery",
    },
    BuiltinTask {
        key: "close_game",
        entry: "Obsyc_CloseGame",
        zh: "关闭游戏",
        en: "Close Game",
    },
    BuiltinTask {
        key: "recipe_explore",
        entry: "Obsyc_RecipeExplore",
        zh: "菜谱探索与配方提示",
        en: "Recipe discovery and hints",
    },
    BuiltinTask {
        key: "auto_cook",
        entry: "Obsyc_AutoCook",
        zh: "自动做菜",
        en: "Auto-Cooking",
    },
    BuiltinTask {
        key: "value_cook",
        entry: "Obsyc_ValueCook",
        zh: "性价比做饭",
        en: "Best-Value Cooking",
    },
    BuiltinTask {
        key: "cooking_inventory_scan_next",
        entry: "Obsyc_CookingInventoryScanNext",
        zh: "扫描料理库存（重构版）",
        en: "Scan Cooking Inventory (Refactored)",
    },
    BuiltinTask {
        key: "cooking_recipe_scan_next",
        entry: "Obsyc_CookingRecipeScanNext",
        zh: "扫描料理菜谱（重构版）",
        en: "Scan Cooking Recipes (Refactored)",
    },
    BuiltinTask {
        key: "shop_bulk_buy",
        entry: "Obsyc_ShopBulkBuy",
        zh: "商店批量购买食材",
        en: "Shop Bulk Buy Ingredients",
    },
    BuiltinTask {
        key: "custom_movement",
        entry: "Obsyc_CustomMovement",
        zh: "自定义移动",
        en: "Custom Movement",
    },
    BuiltinTask {
        key: crate::FishingScene::Coast.task_name(),
        entry: crate::FishingScene::Coast.entry(),
        zh: "海岸巡逻自动钓鱼",
        en: "Coastal Patrol Auto-Fishing",
    },
    BuiltinTask {
        key: crate::FishingScene::Bazaar.task_name(),
        entry: crate::FishingScene::Bazaar.entry(),
        zh: "星空街市绕桥自动钓鱼",
        en: "Galactic Bazaar Bridge Auto-Fishing",
    },
    BuiltinTask {
        key: crate::FishingScene::Pond.task_name(),
        entry: crate::FishingScene::Pond.entry(),
        zh: "鱼塘自动钓鱼",
        en: "Pond Auto-Fishing",
    },
    BuiltinTask {
        key: "island_map_init",
        entry: "Obsyc_IslandMapInit",
        zh: "岛屿地图初始化 / 重建（自动化扫图）",
        en: "Island Map Init / Rebuild (Automated Scan)",
    },
    BuiltinTask {
        key: "island_map_update",
        entry: "Obsyc_IslandMapUpdate",
        zh: "岛屿地图更新（自动化增量扫图）",
        en: "Island Map Update (Automated Incremental Scan)",
    },
    BuiltinTask {
        key: "auto_navigate",
        entry: "Obsyc_AutoNavigate",
        zh: "自动寻路（前往星空街市 / 找友邻）",
        en: "Auto-Navigate (Galactic Bazaar / Neighbors)",
    },
    BuiltinTask {
        key: "npc_chat",
        entry: "Obsyc_NpcChat",
        zh: "自动找友邻聊天",
        en: "Auto-Chat with Neighbor",
    },
    BuiltinTask {
        key: "npc_visit",
        entry: "Obsyc_NpcVisit",
        zh: "友邻任务",
        en: "Neighbor visit",
    },
    BuiltinTask {
        key: "star_visit",
        entry: "Obsyc_StarVisit",
        zh: "星空码拜访",
        en: "Visit by Star Code",
    },
    BuiltinTask {
        key: "redeem_codes",
        entry: "Obsyc_RedeemCodes",
        zh: "兑换码兑换",
        en: "Redeem Gift Codes",
    },
    BuiltinTask {
        key: "shop_item_scan",
        entry: "Obsyc_ShopItemScan",
        zh: "格连商店物品识别",
        en: "Scan Items at Glenn's Goods",
    },
    BuiltinTask {
        key: crate::FishingScene::SixPond.task_name(),
        entry: crate::FishingScene::SixPond.entry(),
        zh: "双排六池钓鱼（顺时针）",
        en: "Clockwise fishing in six ponds",
    },
    BuiltinTask {
        key: "six_calibration",
        entry: "Obsyc_SixCalibration",
        zh: "双排六池校准（一键 / 原地）",
        en: "Six-pond calibration (automatic or stationary)",
    },
    BuiltinTask {
        key: "glen_auto_select_daily_fish",
        entry: "Obsyc_GlenAutoSelectDailyFish",
        zh: "格连自动勾选当日钓获鱼",
        en: "Select Today's Catch at Glenn's Goods",
    },
    BuiltinTask {
        key: "tree_chopping",
        entry: "Obsyc_TreeChopping",
        zh: "自动砍树",
        en: "Auto Tree Chopping",
    },
    BuiltinTask {
        key: "tree_chopping_pickup",
        entry: "Obsyc_TreeChoppingPickup",
        zh: "拾取砍树掉落物",
        en: "Pick Up Tree Drops",
    },
    BuiltinTask {
        key: "beachcombing",
        entry: "Obsyc_Beachcombing",
        zh: "海岸巡逻自动赶海",
        en: "Coastal Patrol Auto-Beachcombing",
    },
];

impl BuiltinTask {
    pub fn named(key: &str) -> Option<Self> {
        ORDINARY.iter().find(|task| task.key == key).copied()
    }

    pub fn label(self, chinese: bool) -> &'static str {
        if chinese {
            self.zh
        } else {
            self.en
        }
    }
}

/// Native IDs are only meaningful within their owning submission.
#[derive(Default)]
pub struct SubmittedJobs(HashMap<i64, Option<(usize, Option<BuiltinTask>)>>);

impl SubmittedJobs {
    pub(crate) fn accepted(&mut self, id: i64, position: usize, entry: &str, key: Option<&str>) {
        let task = ORDINARY
            .iter()
            .find(|task| task.entry == entry && key.is_none_or(|k| k == task.key));
        self.register(id, position, task.copied());
    }

    // Appended native jobs have no trusted task key. Reserve all original
    // positions, including submissions that failed before receiving an ID.
    pub(crate) fn append(&mut self, expected: usize, ids: &[i64]) -> usize {
        for (offset, &id) in ids.iter().enumerate() {
            self.register(id, expected + offset + 1, None);
        }
        expected + ids.len()
    }

    fn register(&mut self, id: i64, position: usize, task: Option<BuiltinTask>) {
        self.0
            .entry(id)
            .and_modify(|slot| *slot = None)
            .or_insert(Some((position, task)));
    }

    pub fn extend_shifted(&mut self, offset: usize, other: &Self) {
        for (&id, slot) in &other.0 {
            match slot {
                Some((position, task)) => self.register(id, offset + position, *task),
                None => {
                    self.0.insert(id, None);
                }
            }
        }
    }

    pub fn lookup(&self, id: i64) -> Option<(usize, Option<BuiltinTask>)> {
        self.0.get(&id).copied().flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_match_bundled_translations() {
        for (chinese, source) in [
            (
                true,
                include_str!("../../../../../resource/i18n/zh_cn.json"),
            ),
            (
                false,
                include_str!("../../../../../resource/i18n/en_us.json"),
            ),
        ] {
            let dictionary: serde_json::Value = serde_json::from_str(source).unwrap();
            for task in ORDINARY {
                assert_eq!(
                    dictionary[format!("task.{}.label", task.key)],
                    task.label(chinese)
                );
            }
        }
    }

    #[test]
    fn ordinary_tasks_cover_non_developer_task_manifests() {
        let tasks_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../tasks");
        let mut expected = std::collections::BTreeMap::new();
        for entry in std::fs::read_dir(tasks_dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
                continue;
            }
            let manifest: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
            let Some(tasks) = manifest.get("task").and_then(serde_json::Value::as_array) else {
                continue;
            };
            for task in tasks {
                if task["developer_only"].as_bool() == Some(true) {
                    continue;
                }
                let key = task["name"].as_str().unwrap().to_owned();
                let entry = task["entry"].as_str().unwrap().to_owned();
                expected.insert(key, entry);
            }
        }
        let actual: std::collections::BTreeMap<_, _> = ORDINARY
            .iter()
            .map(|task| (task.key.to_owned(), task.entry.to_owned()))
            .collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn appended_jobs_do_not_reuse_positions_after_partial_submission() {
        let mut jobs = SubmittedJobs::default();
        jobs.accepted(91, 2, "Obsyc_ClaimMail", Some("claim_mail"));
        let expected = jobs.append(2, &[92, 93]);
        assert_eq!(expected, 4);
        assert_eq!(jobs.lookup(91), Some((2, BuiltinTask::named("claim_mail"))));
        assert_eq!(jobs.lookup(92), Some((3, None)));
        assert_eq!(jobs.lookup(93), Some((4, None)));
        assert_eq!(jobs.append(expected, &[]), expected);
    }

    #[test]
    fn native_ids_are_scoped_and_do_not_follow_queue_edits() {
        let mut first = SubmittedJobs::default();
        let mut queue = [
            ("Obsyc_ClaimMail", "claim_mail"),
            ("Obsyc_TreeChopping", "tree_chopping"),
        ];
        first.accepted(91, 2, queue[1].0, Some(queue[1].1));
        queue.reverse();
        let mut next = SubmittedJobs::default();
        next.accepted(91, 1, queue[1].0, Some(queue[1].1));
        assert_eq!(next.lookup(91), Some((1, BuiltinTask::named("claim_mail"))));
        assert_eq!(
            first.lookup(91),
            Some((2, BuiltinTask::named("tree_chopping")))
        );
        first.accepted(91, 3, "Obsyc_ClaimMail", None);
        assert!(first.lookup(91).is_none());
        assert!(first.lookup(999).is_none());
        for (id, entry, key) in [
            (1, "AccountBatch", "claim_mail"),
            (2, "Obsyc_ClaimMail", "custom-private"),
            (3, "Obsyc_ClaimEvents", "claim_mail"),
            (4, "Obsyc_ClaimMail", "batch/claim_mail"),
            (5, "Obsyc_ClaimMail\nhttps://example.invalid", "claim_mail"),
            (6, "Obsyc_ClaimMail", "claim_mail\ntoken=secret123456"),
            (7, "C:\\Private\\Obsyc_ClaimMail", "claim_mail"),
        ] {
            first.accepted(id, 1, entry, Some(key));
            assert_eq!(first.lookup(id), Some((1, None)));
        }
    }

    #[test]
    fn extend_shifted_preserves_multi_segment_positions_and_invalidates_collisions() {
        let mut all = SubmittedJobs::default();
        let mut seg0 = SubmittedJobs::default();
        seg0.accepted(11, 1, "Obsyc_CloseGame", Some("close_game"));
        all.extend_shifted(0, &seg0);

        let mut seg1 = SubmittedJobs::default();
        seg1.accepted(21, 1, "Obsyc_StartGame", Some("start_game"));
        seg1.accepted(22, 2, "Obsyc_ClaimMail", Some("claim_mail"));
        all.extend_shifted(2, &seg1);

        assert_eq!(all.lookup(11), Some((1, BuiltinTask::named("close_game"))));
        assert_eq!(all.lookup(21), Some((3, BuiltinTask::named("start_game"))));
        assert_eq!(all.lookup(22), Some((4, BuiltinTask::named("claim_mail"))));

        let mut colliding = SubmittedJobs::default();
        colliding.accepted(21, 1, "Obsyc_ClaimMail", Some("claim_mail"));
        all.extend_shifted(4, &colliding);
        assert!(all.lookup(21).is_none());
    }
}

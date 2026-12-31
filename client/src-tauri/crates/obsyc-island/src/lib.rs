//! Shared island frame model, interaction targets and analytics.
//! Rendering is Windows-only. The data model has no dependency on the desktop shell.
use serde::Deserialize;

pub mod comparison;
pub mod data;
pub mod harvest;
pub mod input;

// Keep the chips in the 210px strip to the right of the extra metrics button.
// Painting and hit testing must agree, including the three-mode beach view.
fn mode_chip_step(count: i32) -> i32 {
    (210 / count.max(1)).clamp(1, 35)
}
#[cfg(windows)]
mod renderer;
pub mod strategy;
#[cfg(windows)]
pub use renderer::*;
#[cfg(windows)]
pub mod window;

#[derive(Clone, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AssistStatus {
    Enabled,
    Disabled,
    Paused,
}

#[derive(Clone, PartialEq, Deserialize)]
pub struct ResidentAssist {
    pub status: AssistStatus,
    pub text: String,
}

#[derive(Clone, PartialEq, Deserialize, Default)]
pub struct Capsule {
    #[serde(skip)]
    pub drawer: Option<Drawer>,
    #[serde(skip)]
    pub panel: Option<Panel>,
    #[serde(default)]
    pub scene: String,
    pub width: u32,
    pub height: u32,
    pub theme: String,
    pub opacity: f32,
    pub today: bool,
    pub locked: bool,
    pub show_dot: bool,
    pub danger: bool,
    pub session: String,
    pub version: String,
    pub delta: String,
    pub labels: [String; 4],
    pub values: [String; 4],
    pub status: String,
    pub detail: String,
    #[serde(skip)]
    pub resident_assist: Option<ResidentAssist>,
    pub progress: f32,
    #[serde(default)]
    pub shimmer: f32,
    pub accent: u32,
}

#[derive(Clone, PartialEq)]
pub enum Panel {
    Harvest { metrics: Vec<(String, String)> },
    Debug { rows: Vec<(String, bool)> },
}

#[derive(Clone, PartialEq, Default, serde::Deserialize)]
#[serde(default)]
pub struct History {
    pub count: usize,
    pub average: f32,
    pub mode: usize,
    pub best: u64,
    pub recent: Vec<Recent>,
    pub names: Vec<[String; 2]>,
    pub unit: String,
    pub modes: Vec<String>,
}

#[derive(Clone, PartialEq, serde::Deserialize)]
pub struct Recent {
    pub key: u64,
    pub cph: f32,
    pub time: String,
    pub selected: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Metric {
    pub label: &'static str,
    pub values: [String; 2],
    pub bars: [f32; 2],
    pub delta: String,
    pub improvement: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VersionList {
    pub cards: Vec<VersionCard>,
    pub offset: usize,
    pub count: usize,
    pub modes: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VersionCard {
    pub title: String,
    pub summary: String,
    pub rate: String,
    pub detail: String,
    pub fraction: f32,
    pub best: bool,
    pub delta: Option<f64>,
}

#[derive(Default, Clone, PartialEq, serde::Deserialize)]
#[serde(default)]
pub struct StrategyPanel {
    pub scopes: Vec<String>,
    pub scope_ids: Vec<u32>,
    pub scope: usize,
    pub views: Vec<String>,
    pub view: usize,
    pub rows: Vec<[String; 4]>,
    pub header: [String; 5],
    pub minimum: String,
    pub goal: usize,
    pub goal_labels: [String; 2],
    pub offset: usize,
    pub count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IconBitmap {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

#[cfg(not(windows))]
pub fn decode_icon_bytes(_bytes: &[u8], _max_side: u32) -> Option<IconBitmap> {
    None
}

#[derive(Default, Clone, Debug, PartialEq, serde::Deserialize)]
#[serde(default)]
pub struct SpeciesEntry {
    pub name: String,
    pub icon_key: String,
    pub rarity: String,
    pub radiant: bool,
    pub count: u64,
    pub revenue: String,
    #[serde(skip)]
    pub icon: Option<std::sync::Arc<IconBitmap>>,
}

#[derive(Default, Clone, Debug, PartialEq, serde::Deserialize)]
#[serde(default)]
pub struct SpeciesPanel {
    pub title: String,
    pub meta: String,
    pub empty: String,
    pub empty_filter: String,
    pub radiant_badge: String,
    pub latest_badge: String,
    pub latest_time: String,
    pub latest_name: String,
    pub latest_icon_key: String,
    pub latest_rarity: String,
    pub latest_radiant: bool,
    #[serde(skip)]
    pub latest_icon: Option<std::sync::Arc<IconBitmap>>,
    pub summary: String,
    pub filters: [String; 4],
    pub counts: [u64; 4],
    pub total_catches: u64,
    pub radiant_total: u64,
    pub gold_total: u64,
    pub purple_total: u64,
    pub filter: u8,
    pub items: Vec<SpeciesEntry>,
    pub offset: usize,
    pub total_rows: usize,
}

#[derive(Clone, PartialEq, Default)]
pub struct Drawer {
    pub details: Vec<String>,
    pub selection: Option<(String, String)>,
    pub filters: Vec<String>,
    pub trend: Vec<[f32; 5]>,
    pub trend_title: String,
    pub trend_empty: String,
    pub unit: String,
    pub count_unit: String,
    pub trend_labels: Vec<String>,
    pub species: Option<SpeciesPanel>,
    pub history: Option<History>,
    pub versions: Option<VersionList>,
    pub strategy: Option<StrategyPanel>,
    pub mode: usize,
    pub metrics: Vec<Metric>,
    pub hidden: u8,
    pub point: Option<usize>,
    pub top: u32,
    pub debug: bool,
    pub controls: Vec<(String, bool)>,
    pub rows: Vec<(String, bool)>,
    pub offset: usize,
    pub count: usize,
    pub capacity: usize,
    pub status: String,
    pub scroll_hover: bool,
    pub menu: bool,
    pub more: String,
}

impl Capsule {
    pub fn assist_height(&self) -> u32 {
        if self.resident_assist.is_some() {
            20
        } else {
            0
        }
    }

    pub fn compact(&self) -> bool {
        self.show_dot && self.width == self.height
    }

    pub fn valid(&self) -> bool {
        (self.compact() || (120..=4096).contains(&self.width))
            && (32..=2048).contains(&self.height)
            && (0.0..=1.0).contains(&self.progress)
            && (0.0..=1.0).contains(&self.shimmer)
            && (0.45..=0.95).contains(&self.opacity)
            && matches!(self.theme.as_str(), "dark" | "light" | "aurora")
            && self
                .labels
                .iter()
                .chain(&self.values)
                .chain([
                    &self.scene,
                    &self.session,
                    &self.version,
                    &self.delta,
                    &self.status,
                    &self.detail,
                ])
                .chain(self.resident_assist.iter().map(|assist| &assist.text))
                .all(|s| s.len() <= 1024)
    }
}

#[derive(Clone, Copy)]
pub struct Scrollbar {
    pub top: f32,
    pub height: f32,
    pub thumb: f32,
    pub length: f32,
    pub max: usize,
}

impl Drawer {
    pub fn scrollbar(&self) -> Option<Scrollbar> {
        let (offset, count, limit, start, height) = if let Some(v) = &self.versions {
            (v.offset, v.count, 4, 71., 298.)
        } else if let Some(s) = &self.strategy {
            (s.offset, s.count, 5, 181., 134.)
        } else if let Some(sp) = &self.species {
            (sp.offset, sp.total_rows, 5, 250., 135.)
        } else {
            let start = if self.debug {
                69.
            } else if self.controls.len() == 4 {
                215.
            } else {
                33.
            };
            (self.offset, self.count, self.capacity, start, 184.)
        };
        if count <= limit || limit == 0 {
            return None;
        }
        let top = self.top as f32 + start;
        let length = (height * limit as f32 / count as f32).max(16.);
        let max = count - limit;
        let thumb = top + (height - length) * offset.min(max) as f32 / max as f32;
        Some(Scrollbar {
            top,
            height,
            thumb,
            length,
            max,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Capsule {
        Capsule {
            drawer: None,
            panel: None,
            scene: "fish".into(),
            width: 484,
            height: 115,
            theme: "dark".into(),
            opacity: 0.94,
            locked: false,
            today: false,
            show_dot: false,
            danger: false,
            session: "本次自动化待开始".into(),
            version: String::new(),
            delta: String::new(),
            labels: ["已钓鱼数", "实际效率", "预估效率", "预计收益"].map(String::from),
            values: ["0条", "—/时", "—/时", "—"].map(String::from),
            status: "待机中".into(),
            detail: "开始自动钓鱼后将实时展示抛竿、瞄准、收线与巡逻状态".into(),
            resident_assist: None,
            progress: 0.0,
            shimmer: 0.0,
            accent: 0x94a3b8,
        }
    }

    #[test]
    fn invalid_dimensions_and_unbounded_text_never_reach_dib() {
        let mut f = sample();
        assert!(f.valid());
        f.width = u32::MAX;
        assert!(!f.valid());
        f.width = 484;
        f.detail = "x".repeat(1025);
        assert!(!f.valid());
    }

    #[test]
    fn shimmer_validation_rejects_nan_and_out_of_range_values() {
        let mut f = sample();
        for valid in [0.0_f32, 0.25, 1.0] {
            f.shimmer = valid;
            assert!(f.valid(), "expected shimmer={valid} to be valid");
        }
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01, 1.01] {
            f.shimmer = invalid;
            assert!(!f.valid(), "expected shimmer={invalid} to be invalid");
        }
    }

    #[cfg(windows)]
    #[test]
    fn premultiplied_capsules_have_transparent_corners_across_themes_and_dpi() {
        let mut f = sample();
        for scale in [100, 125, 150, 175] {
            f.width = 484 * scale / 100;
            f.height = (115 * scale + 50) / 100;
            for theme in ["light", "dark", "aurora"] {
                f.theme = theme.into();
                f.detail = "Long text · 超长文本 ".repeat(18);
                let pixels = crate::render(&f).unwrap();
                assert_eq!(pixels.len(), (4 * f.width * f.height) as usize);
                assert_eq!(pixels[3], 0);
                assert!(pixels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|p| p[0] <= p[3] && p[1] <= p[3] && p[2] <= p[3]));
                assert!(pixels.as_chunks::<4>().0.iter().any(|p| p[3] > 200));
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn decode_icon_bytes_and_render_enriched_island_drawers() {
        // Invalid bytes must fail gracefully without panicking.
        assert!(crate::decode_icon_bytes(&[], 36).is_none());
        assert!(crate::decode_icon_bytes(b"not a png", 36).is_none());

        // Minimal valid 1x1 red RGBA PNG decoded to premultiplied 32bpp PBGRA.
        const ONE_PX_PNG: &[u8] = &[
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00,
            0x00, 0x1F, 0x15, 0xC4, 0x89, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x44, 0x41, 0x54, 0x78,
            0x9C, 0x63, 0xF8, 0xCF, 0xC0, 0xF0, 0x1F, 0x00, 0x05, 0x00, 0x01, 0xFF, 0x89, 0x99,
            0x3D, 0x1D, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
        ];
        let bmp = crate::decode_icon_bytes(ONE_PX_PNG, 36).expect("valid 1x1 PNG should decode");
        assert_eq!(bmp.width, 1);
        assert_eq!(bmp.height, 1);
        assert_eq!(bmp.pixels.len(), 4);
        let icon = std::sync::Arc::new(bmp);

        // Tab 0 with Bézier trend + hover tooltip + species icons + gold/purple drop rates.
        let mut f0 = sample();
        f0.width = 484;
        f0.height = 542;
        f0.drawer = Some(Drawer {
            top: 118,
            controls: vec![
                ("当前状态".into(), true),
                ("单次对比".into(), false),
                ("版本对比".into(), false),
                ("策略建议".into(), false),
            ],
            trend_title: "效率趋势".into(),
            trend_empty: "暂无趋势数据".into(),
            unit: "条/时".into(),
            count_unit: "条".into(),
            trend_labels: vec![
                "实际效率".into(),
                "预估效率".into(),
                "累计渔获".into(),
                "累计失败".into(),
            ],
            trend: vec![
                [0.0, 96.0, 102.0, 6.0, 0.0],
                [5.0, 118.0, 121.0, 14.0, 1.0],
                [10.0, 134.0, 130.0, 24.0, 1.0],
                [15.0, 128.5, 131.2, 33.0, 2.0],
            ],
            hidden: 0b0010,
            point: Some(2),
            more: "更多".into(),
            species: Some(SpeciesPanel {
                title: "本次已钓鱼种".into(),
                meta: "33条 · 2种 · ≈6,420".into(),
                empty: "暂无渔获".into(),
                empty_filter: "无匹配渔获".into(),
                radiant_badge: "焕彩".into(),
                latest_badge: "最新".into(),
                latest_time: "14:39".into(),
                latest_name: "波士顿龙虾".into(),
                latest_icon_key: "波纹龙虾".into(),
                latest_rarity: "gold".into(),
                latest_radiant: true,
                latest_icon: Some(icon.clone()),
                summary: "合计 33条 · ≈6,420".into(),
                filters: ["全部".into(), "金".into(), "紫".into(), "焕彩".into()],
                counts: [1, 3, 9, 20],
                total_catches: 33,
                radiant_total: 1,
                gold_total: 4,
                purple_total: 9,
                filter: 0,
                items: vec![
                    SpeciesEntry {
                        name: "波士顿龙虾".into(),
                        icon_key: "波纹龙虾".into(),
                        rarity: "gold".into(),
                        radiant: true,
                        count: 4,
                        revenue: "≈3,600".into(),
                        icon: Some(icon),
                    },
                    SpeciesEntry {
                        name: "大黄鱼".into(),
                        icon_key: "大黄鱼".into(),
                        rarity: "purple".into(),
                        radiant: false,
                        count: 9,
                        revenue: "≈1,820".into(),
                        icon: None,
                    },
                ],
                offset: 0,
                total_rows: 1,
            }),
            ..Default::default()
        });

        for theme in ["dark", "light", "aurora"] {
            f0.theme = theme.into();
            let pixels = crate::render(&f0).unwrap();
            assert_eq!(pixels.len(), (4 * f0.width * f0.height) as usize);
            assert!(pixels.as_chunks::<4>().0.iter().any(|p| p[3] > 200));
        }

        // Tab 1 with expanded 8 metrics (including 出金率/出紫率) and floating bottom-right menu.
        let mut f1 = sample();
        f1.width = 484;
        f1.height = 664;
        f1.drawer = Some(Drawer {
            top: 118,
            controls: vec![
                ("当前状态".into(), false),
                ("单次对比".into(), true),
                ("版本对比".into(), false),
                ("策略建议".into(), false),
            ],
            unit: "条/时".into(),
            count_unit: "条".into(),
            menu: true,
            more: "更多".into(),
            history: Some(History {
                count: 182,
                average: 128.1,
                mode: 0,
                best: 2,
                unit: "条/时".into(),
                modes: vec!["全部".into(), "海岸".into(), "鱼塘".into()],
                recent: vec![
                    Recent {
                        key: 1,
                        cph: 23.0,
                        time: "13:15".into(),
                        selected: false,
                    },
                    Recent {
                        key: 2,
                        cph: 205.0,
                        time: "00:37".into(),
                        selected: false,
                    },
                    Recent {
                        key: 3,
                        cph: 2.0,
                        time: "B对比".into(),
                        selected: true,
                    },
                    Recent {
                        key: 4,
                        cph: 10.2,
                        time: "本次 A".into(),
                        selected: false,
                    },
                ],
                names: vec![
                    ["12-22 14:05".into(), "v0.3.0-beta.4".into()],
                    ["12-22 12:56".into(), "v0.3.0-beta.4".into()],
                ],
            }),
            metrics: [
                "效率",
                "上鱼率",
                "失败率",
                "时均收益",
                "出金率",
                "出紫率",
                "渔获数",
                "时长",
            ]
            .into_iter()
            .map(|label| Metric {
                label,
                values: ["12.5%".into(), "8.0%".into()],
                bars: [0.62, 0.40],
                delta: "+4.5pt".into(),
                improvement: 4.5,
            })
            .collect(),
            ..Default::default()
        });
        let pixels = crate::render(&f1).unwrap();
        assert_eq!(pixels.len(), (4 * f1.width * f1.height) as usize);
        assert!(pixels.as_chunks::<4>().0.iter().any(|p| p[3] > 200));
    }
}

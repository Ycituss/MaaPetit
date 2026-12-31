//! Public ZIP screenshots. Only flattened, masked pixels leave this module.
use super::{has_extension, Candidate, ExportEntry};
use image::{imageops, ImageFormat, ImageReader, Limits, Rgb, RgbImage};
use std::{
    fs::{self, File},
    io::{self, BufWriter, Read, Write},
    path::Path,
};

const MAX_INPUT: u64 = 24 * 1024 * 1024;
const MAX_PIXELS: u64 = 16_000_000;
const MAX_SHOTS: usize = 3;
const MAX_ATTEMPTS: usize = 6;

#[derive(Default)]
pub(super) struct Screenshots {
    errors: Vec<Candidate>,
    vision: Vec<Candidate>,
    skipped: usize,
}

impl Screenshots {
    // Callers enumerate newest first. Bound decoder work even on a large debug folder.
    pub(super) fn consider(&mut self, candidate: Candidate) {
        let queue = match candidate.relative_name.split_once('/') {
            Some(("on_error", name)) if !name.contains('/') => &mut self.errors,
            Some(("vision", name)) if !name.contains('/') => &mut self.vision,
            _ => {
                self.skipped += 1;
                return;
            }
        };
        if queue.len() < MAX_ATTEMPTS {
            queue.push(candidate);
        } else {
            self.skipped += 1;
        }
    }

    pub(super) fn stage(&mut self, temp: &Path) -> Vec<ExportEntry> {
        let mut output = Vec::new();
        let mut errors = self.errors.drain(..);
        let first = errors.by_ref().take(2).collect::<Vec<_>>();
        for candidate in first.into_iter().chain(self.vision.drain(..)).chain(errors) {
            if output.len() == MAX_SHOTS {
                self.skipped += 1;
                continue;
            }
            let number = output.len() + 1;
            let dest = temp.join(format!("shot-{number}.png"));
            let Ok(image) = masked_frame(&candidate.source_path) else {
                self.skipped += 1;
                continue;
            };
            if write_png(&image, &dest).is_err() {
                self.skipped += 1;
                continue;
            }
            let category = if candidate.relative_name.starts_with("on_error/") {
                "on_error"
            } else {
                "vision"
            };
            output.push(ExportEntry {
                source_path: dest,
                archive_name: format!("{category}/{number}.png"),
            });
        }
        output
    }

    pub(super) fn skipped(&self) -> usize {
        self.skipped
    }
}

fn write_png(image: &RgbImage, path: &Path) -> io::Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    image
        .write_to(&mut writer, ImageFormat::Png)
        .map_err(io::Error::other)?;
    writer.flush()
}

fn masked_frame(path: &Path) -> io::Result<RgbImage> {
    let invalid = || io::Error::from(io::ErrorKind::InvalidData);
    let info = fs::symlink_metadata(path)?;
    if !info.is_file() || info.len() > MAX_INPUT {
        return Err(invalid());
    }
    let mut bytes = Vec::new();
    File::open(path)?
        .take(MAX_INPUT + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 != info.len() {
        return Err(invalid());
    }
    let expected = if has_extension(path, &["png"]) {
        ImageFormat::Png
    } else {
        ImageFormat::Jpeg
    };
    if image::guess_format(&bytes).ok() != Some(expected) {
        return Err(invalid());
    }
    let mut limits = Limits::default();
    limits.max_image_width = Some(7680);
    limits.max_image_height = Some(4320);
    limits.max_alloc = Some(128 * 1024 * 1024);
    let reader = || {
        let mut reader = ImageReader::with_format(io::Cursor::new(&bytes), expected);
        reader.limits(limits.clone());
        reader
    };
    let (width, height) = reader().into_dimensions().map_err(|_| invalid())?;
    if width < 960 || height < 600 || u64::from(width) * u64::from(height) > MAX_PIXELS {
        return Err(invalid());
    }
    let decoded = reader().decode().map_err(|_| invalid())?;
    // Composite transparent pixels before discarding alpha. Hidden RGB must stay hidden.
    let rgb = if decoded.color().has_alpha() {
        let mut canvas = RgbImage::new(width, height);
        for (dst, src) in canvas.pixels_mut().zip(decoded.into_rgba8().pixels()) {
            *dst = Rgb([0, 1, 2].map(|c| (u16::from(src[c]) * u16::from(src[3]) / 255) as u8));
        }
        canvas
    } else {
        decoded.into_rgb8()
    };
    let mut image = if width > 1920 {
        imageops::resize(
            &rgb,
            1920,
            (height * 1920 + width / 2) / width,
            imageops::FilterType::Triangle,
        )
    } else {
        rgb
    };
    let full = Frame {
        left: 0,
        top: 0,
        right: image.width(),
        bottom: image.height(),
    };
    let inner = viewport(&image);
    if inner.is_none() && !full.plausible() {
        return Err(invalid());
    }
    // `viewport` finds a game window on a desktop. It misses black bars around a night scene, or
    // under another window, so every part of the picture that may be the game is covered too.
    let areas = obsyc_telemetry::game_areas(image.width(), image.height());
    for [left, top, right, bottom] in areas.map_err(io::Error::other)? {
        let area = Frame {
            left,
            top,
            right,
            bottom,
        };
        area.cover(&mut image)?;
    }
    if let Some(frame) = inner {
        frame.cover(&mut image)?;
    }
    Ok(image)
}

#[derive(Clone, Copy)]
struct Frame {
    left: u32,
    top: u32,
    right: u32,
    bottom: u32,
}

impl Frame {
    fn plausible(self) -> bool {
        let ratio = (self.right - self.left) as f64 / (self.bottom - self.top) as f64;
        [16.0 / 9.0, 1.6, 21.0 / 9.0, 32.0 / 9.0]
            .iter()
            .any(|aspect| (ratio / aspect - 1.0).abs() <= 0.05)
    }

    fn cover(self, image: &mut RgbImage) -> io::Result<()> {
        let width = self.right - self.left;
        let height = self.bottom - self.top;
        let [[x, y, _, _], phone] =
            obsyc_telemetry::uid_mask_bounds(width, height).map_err(io::Error::other)?;
        // #908 anchors to the game client. Allow 20 extra columns and four rows
        // and two outer pixels for a compressed or resampled window edge.
        let pad = |pixels: u32| {
            (width * pixels)
                .div_ceil(1280)
                .min((height * pixels).div_ceil(720))
        };
        let mut black = |left: u32, top: u32, right: u32, bottom: u32| {
            for row in self.top + top..(self.top + bottom).min(image.height()) {
                for col in self.left + left..(self.left + right).min(image.width()) {
                    image.put_pixel(col, row, Rgb([0; 3]));
                }
            }
        };
        black(
            x.saturating_sub(pad(20)),
            y.saturating_sub(pad(4)),
            width + 2,
            height + 2,
        );
        // The phone's line is not at an edge: four pixels of slack on every side.
        let [left, top, right, bottom] = phone;
        black(
            left.saturating_sub(pad(4)),
            top.saturating_sub(pad(4)),
            right + pad(4),
            bottom + pad(4),
        );
        Ok(())
    }
}

// Sample rows and columns symmetrically. A few bright icons in a black bar
// should not move the viewport. Four continuous seams distinguish a window
// from isolated UI lines such as the Windows taskbar.
struct Axis<'a> {
    image: &'a RgbImage,
    vertical: bool,
    size: u32,
    span: u32,
}

impl Axis<'_> {
    fn pixel(&self, line: u32, along: u32) -> [u8; 3] {
        if self.vertical {
            self.image.get_pixel(line, along).0
        } else {
            self.image.get_pixel(along, line).0
        }
    }

    fn dark_inset(&self, reverse: bool) -> u32 {
        for inset in 0..self.size * 2 / 5 {
            let line = if reverse {
                self.size - 1 - inset
            } else {
                inset
            };
            let bright = (0..48).filter(|i| {
                self.pixel(line, self.span * (24 + i) / 96)
                    .iter()
                    .any(|v| *v > 16)
            });
            if bright.take(10).count() == 10 {
                return inset;
            }
        }
        0
    }

    fn strength(&self, line: u32, start: u32, end: u32) -> usize {
        (0..48)
            .filter(|i| {
                let along = start + (end - start) * (2 * i + 1) / 96;
                let contrast = |a, b| {
                    let p = self.pixel(a, along);
                    let q = self.pixel(b, along);
                    p[0].abs_diff(q[0])
                        .max(p[1].abs_diff(q[1]))
                        .max(p[2].abs_diff(q[2]))
                };
                let step = contrast(line, line - 1);
                step >= 2
                    && step >= contrast(line - 1, line - 2)
                    && step > contrast(line + 1, line)
                    && (step >= 4 || contrast(line + 1, line - 2) >= 4)
            })
            .count()
    }

    fn spans(&self) -> Vec<(u32, u32)> {
        let margin = self.span * 35 / 100;
        let candidates = |reverse: bool| {
            (2..self.size * 2 / 5)
                .map(|d| if reverse { self.size - d } else { d })
                .filter(|line| self.strength(*line, margin, self.span - margin) >= 36)
                .take(5)
                .collect::<Vec<_>>()
        };
        let mut spans = Vec::new();
        let ends = candidates(true);
        for start in candidates(false) {
            for &end in &ends {
                if end - start >= self.size / 2 {
                    spans.push((start, end));
                }
            }
        }
        spans
    }
}

fn viewport(image: &RgbImage) -> Option<Frame> {
    let (width, height) = image.dimensions();
    let x = Axis {
        image,
        vertical: true,
        size: width,
        span: height,
    };
    let y = Axis {
        image,
        vertical: false,
        size: height,
        span: width,
    };
    let right = x.dark_inset(true);
    let bottom = y.dark_inset(true);
    if right >= 3 || bottom >= 3 {
        let inner = Frame {
            left: x.dark_inset(false),
            top: y.dark_inset(false),
            right: width - right,
            bottom: height - bottom,
        };
        if inner.plausible() {
            return Some(inner);
        }
    }
    let widths = x.spans();
    if widths.is_empty() {
        return None;
    }
    let heights = y.spans();
    let mut best = None;
    let mut best_score = 0;
    for (left, right) in widths {
        for &(top, bottom) in &heights {
            let frame = Frame {
                left,
                top,
                right,
                bottom,
            };
            if !frame.plausible() {
                continue;
            }
            let scores = [
                x.strength(left, top, bottom),
                x.strength(right, top, bottom),
                y.strength(top, left, right),
                y.strength(bottom, left, right),
            ];
            let score = scores.iter().sum::<usize>();
            if scores.iter().all(|hits| *hits >= 32) && score > best_score {
                best_score = score;
                best = Some(frame);
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wider_game_frame_covers_digits_past_legacy_mask_without_clipping_button() {
        let mut image = RgbImage::from_pixel(1340, 720, Rgb([180; 3]));
        // A legacy 1280-wide mask ends 60 pixels before the actual corner.
        for y in 700..720 {
            for x in 1140..1280 {
                image.put_pixel(x, y, Rgb([0; 3]));
            }
        }
        let frame = Frame {
            left: 0,
            top: 0,
            right: 1340,
            bottom: 720,
        };
        assert!(frame.plausible());
        frame.cover(&mut image).unwrap();
        assert_eq!(image.get_pixel(1300, 710), &Rgb([0; 3]));
        assert_eq!(image.get_pixel(1180, 696), &Rgb([0; 3]));
        assert_eq!(image.get_pixel(1300, 693), &Rgb([180; 3]));
    }

    /// Draws the phone in the game window `frame`, its UID line in pure red. Distances are in
    /// 1280x720 pixels, measured on recordings of the game at 16:9, 16:10 and 21:9.
    fn draw_phone(image: &mut RgbImage, frame: Frame) {
        let (width, height) = (frame.right - frame.left, frame.bottom - frame.top);
        let scale = (f64::from(width) / 1280.0).min(f64::from(height) / 720.0);
        let mut fill = |left: f64, top: f64, right: f64, bottom: f64, color: [u8; 3]| {
            let y = |v: f64| f64::from(frame.top) + f64::from(height) / 2.0 + v * scale;
            let x = |v: f64| f64::from(frame.left) + v * scale;
            for row in y(top).floor() as u32..y(bottom).ceil() as u32 {
                for col in x(left).floor() as u32..x(right).ceil() as u32 {
                    image.put_pixel(col, row, Rgb(color));
                }
            }
        };
        fill(96.0, -303.0, 502.0, 303.0, [236, 234, 212]);
        fill(147.0, -209.5, 253.0, -194.5, [255, 0, 0]);
    }

    /// Draws the UID in the corner of the game window `frame`, in pure red.
    fn draw_corner(image: &mut RgbImage, frame: Frame) {
        let (width, height) = (frame.right - frame.left, frame.bottom - frame.top);
        let scale = (f64::from(width) / 1280.0).min(f64::from(height) / 720.0);
        let from = |edge: u32, distance: f64| (f64::from(edge) - distance * scale) as u32;
        for y in from(frame.bottom, 13.0)..from(frame.bottom, 4.0) {
            for x in from(frame.right, 133.0)..from(frame.right, 36.0) {
                image.put_pixel(x, y, Rgb([255, 0, 0]));
            }
        }
    }

    fn reddish(image: &RgbImage) -> usize {
        image
            .pixels()
            .filter(|pixel| pixel[0] > pixel[1].saturating_add(40))
            .count()
    }

    #[test]
    fn exported_picture_shows_no_uid_with_the_phone_open() {
        let dir = std::env::temp_dir().join(format!("masked-phone-test-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let _cleanup = super::super::TempExportDir(dir.clone());
        for (width, height) in [(1280, 720), (2560, 1600), (2560, 1080)] {
            let mut image = RgbImage::from_pixel(width, height, Rgb([70, 140, 90]));
            draw_phone(
                &mut image,
                Frame {
                    left: 0,
                    top: 0,
                    right: width,
                    bottom: height,
                },
            );
            assert!(reddish(&image) > 0);
            let path = dir.join(format!("{width}x{height}.png"));
            image.save(&path).unwrap();
            let masked = masked_frame(&path).unwrap();
            assert_eq!(reddish(&masked), 0, "{width}x{height}");
        }
    }

    #[test]
    fn exported_picture_shows_no_uid_when_bars_around_the_game_go_unnoticed() {
        let dir = std::env::temp_dir().join(format!("masked-bars-test-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let _cleanup = super::super::TempExportDir(dir.clone());
        // Bars above and below, then at the sides.
        for (width, height, [left, top, right, bottom]) in [
            (1152, 720, [0, 36, 1152, 684]),
            (1720, 720, [220, 0, 1500, 720]),
        ] {
            let frame = Frame {
                left,
                top,
                right,
                bottom,
            };
            // A night scene, as dark as the bars.
            let mut image = RgbImage::from_pixel(width, height, Rgb([14, 16, 15]));
            draw_phone(&mut image, frame);
            draw_corner(&mut image, frame);
            assert!(reddish(&image) > 0);
            let path = dir.join(format!("{width}x{height}.png"));
            image.save(&path).unwrap();
            let masked = masked_frame(&path).unwrap();
            assert_eq!(reddish(&masked), 0, "{width}x{height}");
        }
    }

    #[test]
    fn game_window_on_a_desktop_covers_its_own_phone_line_only() {
        let desktop = Rgb([180; 3]);
        let mut image = RgbImage::from_pixel(1920, 1080, desktop);
        let frame = Frame {
            left: 400,
            top: 200,
            right: 1680,
            bottom: 920,
        };
        draw_phone(&mut image, frame);
        frame.cover(&mut image).unwrap();
        assert_eq!(reddish(&image), 0);
        // Where the line would be if the picture were all game.
        assert_eq!(image.get_pixel(300, 240), &desktop);
        // The rest of the phone stays: the name above the line, the icons beside and below it.
        for (x, y) in [(530, 335), (700, 370), (530, 420)] {
            assert_eq!(image.get_pixel(x, y), &Rgb([236, 234, 212]), "{x},{y}");
        }
    }
}

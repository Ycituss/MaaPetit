//! Apply the shared small UID masks to the screenshots of a failed task.
use std::io::Cursor;

use image::{codecs::jpeg::JpegEncoder, ImageFormat, Rgb};
use serde::Deserialize;

mod geometry;

/// The quality the agent saves its own pictures with.
const JPEG_QUALITY: u8 = 90;

#[derive(Deserialize)]
struct Policy {
    reference_size: [u32; 2],
    uid_roi: [u32; 4],
    /// The UID line in the title of the in-game phone. Taller and wider than the line, for the
    /// agent's pictures: they are squeezed to 1280x720, which moves it at 16:10 and 21:9.
    phone_uid_roi: [u32; 4],
    /// Shapes of a game that can have black bars at its sides: 16:10, 16:9, and 21:9 on a screen
    /// that is wider still.
    pillarbox_shapes: Vec<[u32; 2]>,
    /// Shapes of a game that can have them above and below. Not 21:9, which would cost every 16:9
    /// picture two more boxes.
    letterbox_shapes: Vec<[u32; 2]>,
    /// The desktop cover: only the UID text, its top clear of the key hints just above it.
    cover_roi: [u32; 4],
}

fn policy() -> Result<&'static Policy, String> {
    static POLICY: std::sync::LazyLock<Result<Policy, String>> = std::sync::LazyLock::new(|| {
        serde_json::from_str(include_str!(
            "../../../../../resource/data/diagnostic_images.json"
        ))
        .map_err(|error| error.to_string())
    });
    POLICY.as_ref().map_err(Clone::clone)
}

/// The parts of a picture of this size the game may fill, as [left, top, right, bottom]: all of it,
/// or its middle between black bars.
pub fn game_areas(width: u32, height: u32) -> Result<Vec<[u32; 4]>, String> {
    let policy = policy()?;
    Ok(geometry::game_areas(
        width,
        height,
        &policy.pillarbox_shapes,
        &policy.letterbox_shapes,
    ))
}

/// Physical client pixels of the UID in diagnostic redaction: the corner of the screen, then the
/// line in the title of the in-game phone. A picture does not tell whether the phone is open. The
/// size is that of the game, which can be any of the `game_areas` of a picture.
pub fn uid_mask_bounds(width: u32, height: u32) -> Result<[[u32; 4]; 2], String> {
    let policy = policy()?;
    let reference = policy.reference_size;
    Ok([
        geometry::uid_bounds(width, height, reference, policy.uid_roi),
        geometry::phone_uid_bounds(width, height, reference, policy.phone_uid_roi),
    ])
}

/// Physical client pixels the desktop cover takes: the UID text, smaller than the redaction
/// box so its top edge stays clear of the key hints above it.
pub fn uid_cover_bounds(width: u32, height: u32) -> Result<[u32; 4], String> {
    let policy = policy()?;
    Ok(geometry::uid_bounds(
        width,
        height,
        policy.reference_size,
        policy.cover_roi,
    ))
}

/// Black out the UID in a PNG or JPEG of the whole game, wherever it may be, and encode it again in
/// the same format. An error means nobody can vouch for the picture: it does not decode, or its size
/// is that of a crop, where the UID may be anywhere.
pub(crate) fn mask_picture(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let format = image::guess_format(bytes).map_err(|error| error.to_string())?;
    let mut image = image::load_from_memory_with_format(bytes, format)
        .map_err(|error| error.to_string())?
        .into_rgb8();
    let (width, height) = image.dimensions();
    if !geometry::is_game_frame(width, height) {
        return Err(format!(
            "{width}x{height} is not the size of a game picture"
        ));
    }
    for [left, top, right, bottom] in game_areas(width, height)? {
        for [x1, y1, x2, y2] in uid_mask_bounds(right - left, bottom - top)? {
            for y in top + y1..top + y2 {
                for x in left + x1..left + x2 {
                    image.put_pixel(x, y, Rgb([0; 3]));
                }
            }
        }
    }
    let mut encoded = Cursor::new(Vec::new());
    match format {
        ImageFormat::Jpeg => {
            image.write_with_encoder(JpegEncoder::new_with_quality(&mut encoded, JPEG_QUALITY))
        }
        _ => image.write_to(&mut encoded, format),
    }
    .map_err(|error| error.to_string())?;
    Ok(encoded.into_inner())
}

#[cfg(test)]
mod cover_tests {
    use super::*;

    #[test]
    fn the_desktop_cover_holds_the_uid_text_inside_the_redaction_box() {
        assert_eq!(uid_cover_bounds(1280, 720).unwrap(), [1140, 705, 1280, 720]);
        // A 1920x1080 frame of 2026-12-20: the UID text spans x 1721..1865, y 1061..1074, and
        // the mouse hints above it end at y 1054.
        let [left, top, right, bottom] = uid_cover_bounds(1920, 1080).unwrap();
        assert!(left < 1721 && right > 1865 && top < 1061 && bottom > 1074);
        assert!(
            top > 1054,
            "the cover's top stays clear of the key hints: {top}"
        );
        for (width, height) in [(1280, 720), (1920, 1080), (1920, 1200), (2560, 1440)] {
            let [left, top, right, bottom] = uid_cover_bounds(width, height).unwrap();
            let [[mask_left, mask_top, mask_right, mask_bottom], _] =
                uid_mask_bounds(width, height).unwrap();
            assert!(left >= mask_left && right <= mask_right && bottom <= mask_bottom);
            assert!(
                top > mask_top,
                "{width}x{height}: the cover's top stays below the box's"
            );
        }
    }
}

#[cfg(test)]
mod mask_tests {
    use super::*;
    use image::{imageops, RgbImage};

    /// A picture (width, height) and the part of it the game fills (left, top, width, height).
    const BARS: [([u32; 2], [u32; 4]); 5] = [
        ([1152, 720], [0, 36, 1152, 648]),  // bars above and below
        ([1720, 720], [220, 0, 1280, 720]), // bars at the sides
        ([1280, 720], [64, 0, 1152, 720]),
        ([2560, 720], [420, 0, 1720, 720]),
        ([1232, 720], [0, 27, 1232, 693]), // the title bar of a macOS window
    ];

    fn encode(image: &RgbImage, format: ImageFormat) -> Vec<u8> {
        let mut bytes = Cursor::new(Vec::new());
        image.write_to(&mut bytes, format).unwrap();
        bytes.into_inner()
    }

    fn masked(image: &RgbImage, format: ImageFormat) -> Vec<u8> {
        mask_picture(&encode(image, format)).unwrap()
    }

    fn decode(bytes: &[u8], format: ImageFormat) -> RgbImage {
        image::load_from_memory_with_format(bytes, format)
            .unwrap()
            .into_rgb8()
    }

    /// A drawn game screen with the phone open. Distances are in 1280x720 pixels, measured on
    /// recordings of the game at 16:9, 16:10 and 21:9.
    fn screen(width: u32, height: u32, uid: bool) -> RgbImage {
        let scale = (f64::from(width) / 1280.0).min(f64::from(height) / 720.0);
        let middle = f64::from(height) / 2.0;
        let mut image = RgbImage::from_pixel(width, height, Rgb([70, 140, 90]));
        let mut fill = |[left, top, right, bottom]: [f64; 4], color: [u8; 3]| {
            for y in top.floor() as u32..bottom.ceil() as u32 {
                for x in left.floor() as u32..right.ceil() as u32 {
                    image.put_pixel(x, y, Rgb(color));
                }
            }
        };
        let phone = |left: f64, top: f64, right: f64, bottom: f64| {
            [
                left * scale,
                middle + top * scale,
                right * scale,
                middle + bottom * scale,
            ]
        };
        fill(phone(96.0, -303.0, 502.0, 303.0), [236, 234, 212]);
        fill(phone(124.0, -235.0, 193.0, -213.0), [90, 80, 60]); // the name
        if uid {
            // The phone sits a little further right at 16:10.
            let aside = if width * 10 < height * 17 { 12.0 } else { 0.0 };
            fill(
                phone(147.0 + aside, -209.5, 253.0 + aside, -194.5),
                [255, 0, 0],
            );
            let (right, bottom) = (f64::from(width), f64::from(height));
            fill(
                [
                    right - 133.0 * scale,
                    bottom - 13.0 * scale,
                    right - 36.0 * scale,
                    bottom - 4.0 * scale,
                ],
                [255, 0, 0],
            );
        }
        image
    }

    /// The game in one part of a picture, black around it.
    fn barred([width, height]: [u32; 2], [left, top, w, h]: [u32; 4], uid: bool) -> RgbImage {
        let mut picture = RgbImage::new(width, height);
        imageops::replace(
            &mut picture,
            &screen(w, h, uid),
            i64::from(left),
            i64::from(top),
        );
        picture
    }

    /// Pixels of the drawn UID. JPEG smears a faint red over the pixels next to it.
    fn uid_pixels(image: &RgbImage) -> usize {
        image
            .pixels()
            .filter(|pixel| pixel[0] > pixel[1].saturating_add(100))
            .count()
    }

    #[test]
    fn the_agent_and_the_client_mask_the_same_pixels() {
        // `tests/test_telemetry.py` and `client/tests/feedbackImages.test.ts` read the same table.
        #[derive(Deserialize)]
        struct Part {
            area: [u32; 4],
            corner: [u32; 4],
            phone: [u32; 4],
        }
        #[derive(Deserialize)]
        struct Case {
            size: [u32; 2],
            parts: Vec<Part>,
        }
        let cases: Vec<Case> =
            serde_json::from_str(include_str!("../../../../../tests/fixtures/uid_boxes.json"))
                .unwrap();
        let edges = |[left, top, width, height]: [u32; 4]| [left, top, left + width, top + height];
        for Case { size, parts } in cases {
            let areas = game_areas(size[0], size[1]).unwrap();
            assert_eq!(areas.len(), parts.len(), "{size:?}");
            for (area, part) in areas.into_iter().zip(parts) {
                assert_eq!(area, edges(part.area), "{size:?}");
                let [left, top, right, bottom] = area;
                let boxes = uid_mask_bounds(right - left, bottom - top)
                    .unwrap()
                    .map(|[x1, y1, x2, y2]| [left + x1, top + y1, left + x2, top + y2]);
                assert_eq!(boxes, [edges(part.corner), edges(part.phone)], "{size:?}");
            }
        }
    }

    #[test]
    fn no_trace_of_the_uid_is_left_with_the_phone_open() {
        // ObsycFramework saves the picture with its short side at 720.
        for (width, height) in [(1280, 720), (1152, 720), (1720, 720)] {
            let (shown, hidden) = (screen(width, height, true), screen(width, height, false));
            assert!(shown != hidden);
            let same = masked(&shown, ImageFormat::Png) == masked(&hidden, ImageFormat::Png);
            assert!(same, "{width}x{height}");
        }
    }

    #[test]
    fn no_trace_of_the_uid_is_left_between_bars() {
        for (size, area) in BARS {
            let (shown, hidden) = (barred(size, area, true), barred(size, area, false));
            assert!(shown != hidden);
            let same = masked(&shown, ImageFormat::Png) == masked(&hidden, ImageFormat::Png);
            assert!(same, "{size:?} {area:?}");
        }
    }

    #[test]
    fn a_jpeg_is_masked_too_and_stays_one() {
        for (size, area) in BARS {
            let shown = encode(&barred(size, area, true), ImageFormat::Jpeg);
            assert!(uid_pixels(&decode(&shown, ImageFormat::Jpeg)) > 0);
            let sent = decode(&mask_picture(&shown).unwrap(), ImageFormat::Jpeg);
            assert_eq!(uid_pixels(&sent), 0, "{size:?} {area:?}");
        }
    }

    #[test]
    fn everything_outside_the_places_of_the_uid_is_kept() {
        let white = RgbImage::from_pixel(1280, 720, Rgb([255; 3]));
        let masked = decode(&masked(&white, ImageFormat::Png), ImageFormat::Png);
        let black = masked.pixels().filter(|pixel| pixel.0 == [0; 3]).count();
        // The two places in a game that fills the picture, then what a 16:10 one between bars at
        // the sides adds to them.
        assert_eq!(black, 140 * 20 + 184 * 48 + 50 * 18 + (166 * 44 - 130 * 27));
        let kept = masked.pixels().filter(|pixel| pixel.0 == [255; 3]).count();
        assert_eq!(black + kept, 1280 * 720);
    }

    #[test]
    fn a_picture_that_may_show_the_uid_anywhere_is_refused() {
        // A crop of the corner, smaller than any game window.
        assert!(mask_picture(&encode(&RgbImage::new(320, 180), ImageFormat::Png)).is_err());
        // A part of a list, too long for a game window.
        assert!(mask_picture(&encode(&RgbImage::new(1280, 5120), ImageFormat::Jpeg)).is_err());
        let mut cut_short = encode(&screen(1280, 720, true), ImageFormat::Png);
        cut_short.truncate(cut_short.len() / 2);
        assert!(mask_picture(&cut_short).is_err());
        assert!(mask_picture(b"not a picture").is_err());
    }
}

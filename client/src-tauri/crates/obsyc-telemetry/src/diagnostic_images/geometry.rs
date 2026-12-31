pub(crate) fn is_game_frame(width: u32, height: u32) -> bool {
    let (w, h) = (u64::from(width), u64::from(height));
    w >= 960 && h >= 600 && (6 * h..=18 * h).contains(&(5 * w))
}

/// The parts of a picture of this size the game may fill, as [left, top, right, bottom]: all of it,
/// then its middle, where a game of another shape sits between black bars. Only the size counts, not
/// the pixels: a night scene is as dark as a bar, and another window can lie over one. Where that
/// misleads the agent's `parse_game_frame`, the task fails, and it is the pictures of failures that
/// are sent. The title bar of a macOS window needs no part of its own, the phone's box has room for
/// it.
pub(crate) fn game_areas(
    width: u32,
    height: u32,
    pillarbox_shapes: &[[u32; 2]],
    letterbox_shapes: &[[u32; 2]],
) -> Vec<[u32; 4]> {
    let fit =
        |side: u32, by: u32, over: u32| (u64::from(side) * u64::from(by) / u64::from(over)) as u32;
    let mut areas = vec![[0, 0, width, height]];
    for &[across, down] in pillarbox_shapes {
        let inner = fit(height, across, down);
        if inner < width {
            let left = (width - inner) / 2;
            areas.push([left, 0, left + inner, height]);
        }
    }
    for &[across, down] in letterbox_shapes {
        let inner = fit(width, down, across);
        if inner < height {
            let top = (height - inner) / 2;
            areas.push([0, top, width, top + inner]);
        }
    }
    areas
}

/// Where `roi`, a box of the reference picture, is in a game picture of this size. On each axis it
/// keeps its distance to one `anchor`: 0 is the left or top edge, 1 the middle, 2 the right or
/// bottom edge. It is rounded outwards and in whole numbers only, so that the agent and the client
/// get the very same pixels.
fn place(
    width: u32,
    height: u32,
    reference: [u32; 2],
    roi: [u32; 4],
    anchor: [i64; 2],
) -> [u32; 4] {
    let size = [width, height].map(i64::from);
    let reference = reference.map(i64::from);
    let [x, y, w, h] = roi.map(i64::from);
    // The UI's scale, the smaller of the two axes, is n / d.
    let (n, d) = if size[0] * reference[1] <= size[1] * reference[0] {
        (size[0], reference[0])
    } else {
        (size[1], reference[1])
    };
    let at = |axis: usize, value: i64| {
        anchor[axis] * size[axis] * d + (2 * value - anchor[axis] * reference[axis]) * n
    };
    let down = |value: i64| (value / (2 * d)) as u32;
    let up = |value: i64| ((value + 2 * d - 1) / (2 * d)) as u32;
    [
        down(at(0, x)),
        down(at(1, y)),
        up(at(0, x + w)),
        up(at(1, y + h)),
    ]
}

/// The UID in the corner keeps its distance to the right and bottom edges.
pub(crate) fn uid_bounds(width: u32, height: u32, reference: [u32; 2], roi: [u32; 4]) -> [u32; 4] {
    place(width, height, reference, roi, [2, 2])
}

/// The in-game phone keeps to the left edge and stays halfway down the screen.
pub(crate) fn phone_uid_bounds(
    width: u32,
    height: u32,
    reference: [u32; 2],
    roi: [u32; 4],
) -> [u32; 4] {
    place(width, height, reference, roi, [0, 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_full_frames_and_inclusive_aspect_thresholds() {
        for (width, height) in [
            (1280, 720),
            (1280, 800),
            (1920, 1200),
            (2560, 1080),
            (960, 800),
            (2160, 600),
        ] {
            assert!(is_game_frame(width, height), "{width}x{height}");
        }
    }

    #[test]
    fn rejects_crops_and_frames_outside_aspect_bounds() {
        for (width, height) in [
            (160, 80),
            (959, 600),
            (960, 599),
            (960, 801),
            (2161, 600),
            (1280, 5120),
        ] {
            assert!(!is_game_frame(width, height), "{width}x{height}");
        }
    }

    #[test]
    fn anchors_the_mask_on_both_axes() {
        for (width, height, expected) in [
            (1280, 720, [1140, 700, 1280, 720]),
            (1280, 800, [1140, 780, 1280, 800]),
            (1920, 1200, [1710, 1170, 1920, 1200]),
            (2560, 1080, [2350, 1050, 2560, 1080]),
            (1280, 5120, [1140, 5100, 1280, 5120]),
        ] {
            assert_eq!(
                uid_bounds(width, height, [1280, 720], [1140, 700, 140, 20]),
                expected
            );
        }
    }

    #[test]
    fn scales_nonzero_margins_and_rounds_outwards() {
        assert_eq!(
            uid_bounds(2560, 1080, [1280, 720], [1139, 699, 139, 19]),
            [2348, 1048, 2557, 1077],
        );
    }
}

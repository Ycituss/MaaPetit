//! Exercise the same export command as the desktop. Keep runtime directory
//! overrides isolated in this single-test integration binary.
use image::{Rgb, RgbImage};
use std::{fs, io::Read, path::PathBuf};

struct Sandbox(PathBuf);

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn desktop_zip_contains_only_reencoded_masked_frames() {
    let root = std::env::temp_dir().join(format!("obsyc-zip-images-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let _cleanup = Sandbox(root.clone());
    obsyc_storage::set_runtime_dirs(Some(root.clone()), Some(root.clone()));
    for directory in [
        "debug/on_error/nested",
        "debug/vision",
        "logs/wardrobe/20260101",
    ] {
        fs::create_dir_all(root.join(directory)).unwrap();
    }
    fs::write(root.join("debug/check.log"), "task_id=321 error_code=17").unwrap();

    let grey = Rgb([170u8; 3]);
    let mut frame = RgbImage::from_pixel(1280, 720, grey);
    let original = root.join("debug/on_error/private-name.png");
    frame.save(&original).unwrap();
    let mut bytes = fs::read(&original).unwrap();
    bytes.extend_from_slice(b"private-trailing-bytes");
    fs::write(&original, &bytes).unwrap();
    for name in [
        "debug/on_error/nested/private.png",
        "logs/wardrobe/20260101/private.png",
        "debug/private.png",
    ] {
        fs::write(root.join(name), &bytes).unwrap();
    }
    fs::write(root.join("debug/on_error/invalid.jpg"), "private").unwrap();
    RgbImage::new(320, 180)
        .save(root.join("debug/vision/crop.png"))
        .unwrap();

    let mut boxed = RgbImage::new(1280, 800);
    image::imageops::replace(&mut boxed, &frame, 0, 40);
    boxed.save(root.join("debug/on_error/private.jpg")).unwrap();
    let mut desktop = RgbImage::from_pixel(1920, 1080, Rgb([60; 3]));
    frame.put_pixel(1270, 710, Rgb([0, 0, 255]));
    image::imageops::replace(&mut desktop, &frame, 170, 90);
    desktop.save(root.join("debug/vision/private.png")).unwrap();

    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let zip = runtime
        .block_on(obsyc_core::export_logs(
            None,
            None,
            None,
            Default::default(),
        ))
        .unwrap();
    let file = fs::File::open(zip).unwrap();
    assert!(file.metadata().unwrap().len() <= 24_500_000);
    let mut archive = zip::ZipArchive::new(file).unwrap();
    let mut sizes = Vec::new();
    let mut text = String::new();
    for i in 0..archive.len() {
        let mut item = archive.by_index(i).unwrap();
        assert!(!item.name().contains("private"));
        if !item.name().ends_with(".png") {
            item.read_to_string(&mut text).unwrap();
            continue;
        }
        let mut encoded = Vec::new();
        item.read_to_end(&mut encoded).unwrap();
        assert!(!encoded.windows(7).any(|part| part == b"private"));
        let image = image::load_from_memory_with_format(&encoded, image::ImageFormat::Png)
            .unwrap()
            .into_rgb8();
        let (x, y) = match image.dimensions() {
            (1280, 720) => (1120, 696),
            (1280, 800) => (1120, 736),
            (1920, 1080) => (1290, 786),
            size => panic!("Unexpected screenshot {size:?}"),
        };
        assert!(image.get_pixel(x, y - 2)[0] > 140);
        assert_eq!(image.get_pixel(x, y), &Rgb([0; 3]));
        assert_eq!(image.get_pixel(x + 150, y + 20), &Rgb([0; 3]));
        assert!(image.get_pixel(400, 200)[0] > 150);
        sizes.push(image.dimensions());
    }
    sizes.sort();
    assert_eq!(sizes, [(1280, 720), (1280, 800), (1920, 1080)]);
    assert!(text.contains("UID-masked screenshots: 3"));
    assert!(text.contains("task_id=321 error_code=17"));
    assert!(!text.contains("private"));
    assert_eq!(fs::read(original).unwrap(), bytes);
}

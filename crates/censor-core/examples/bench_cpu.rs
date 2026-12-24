//! Offline CPU timings on deterministic, synthetic inputs. No model or file I/O.
//! cargo run --locked --release -p censor-core --example bench_cpu
use censor_core::{BBox, Region, RegionKind, eromanga_seg::detect_without_model, mask};
use image::{DynamicImage, GrayImage, Luma, Rgb, RgbImage};
use sha2::{Digest, Sha256};
use std::{hint::black_box, time::Instant};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 1808;

fn bench(name: &str, mut run: impl FnMut() -> GrayImage) {
    let expected = run();
    let mut samples = [0; 11];
    for sample in &mut samples {
        let start = Instant::now();
        let result = black_box(run());
        *sample = start.elapsed().as_nanos();
        assert_eq!(result.as_raw(), expected.as_raw());
    }
    samples.sort_unstable();
    println!(
        "{name}: median_us={:.3} pixels={} sha256={:x} ns={samples:?}",
        samples[samples.len() / 2] as f64 / 1000.0,
        mask::count_nonzero(&expected),
        Sha256::digest(expected.as_raw()),
    );
}

fn main() {
    let shared = GrayImage::from_fn(WIDTH, HEIGHT, |x, y| Luma([(x + 3 * y) as u8]));
    let regions: Vec<_> = (0..64)
        .map(|i| {
            let bbox = BBox {
                x: 60 + 280 * (i % 4),
                y: 60 + 100 * (i / 4),
                width: 216,
                height: 12,
            };
            Region::new(RegionKind::BlackBar, bbox)
        })
        .collect();
    for n in [1, 8, 64] {
        bench(&format!("union_{n}"), || {
            mask::enabled_mask(&regions[..n], &shared)
        });
    }
    for scene in ["flat", "bars", "paper"] {
        let page = DynamicImage::ImageRgb8(RgbImage::from_fn(WIDTH, HEIGHT, |x, y| {
            let tone = match scene {
                "flat" => 240,
                "bars" if (360..920).contains(&x) && (640..880).contains(&y) && y % 48 < 16 => 0,
                "bars" => 115 + (x * 3 + y * 5) % 120,
                _ if (360..920).contains(&x) && (640..880).contains(&y) && y % 48 < 16 => 255,
                _ if x % 83 < 3 || y % 113 < 3 => 15,
                _ => 165 + (x * 7 + y * 11) % 85,
            };
            Rgb([tone as u8; 3])
        }));
        bench(scene, || detect_without_model(&page, true).unwrap().mask);
    }
}

//! Replay an old binary paste with the same predicted pixels and soft detector mask.
//! No inference or file writes. Only meaningful for old outputs with matching masks.
use anyhow::{Result, ensure};
use censor_core::{inpaint::composite, media::decode_image};
use std::path::PathBuf;

fn main() -> Result<()> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(Into::into).collect();
    ensure!(
        args.len() == 3,
        "expected original, old output, matching mask"
    );
    let source = decode_image(&args[0])?.into_rgb8();
    let old = decode_image(&args[1])?.into_rgb8();
    let mask = decode_image(&args[2])?.into_luma8();
    ensure!(
        source.dimensions() == old.dimensions() && old.dimensions() == mask.dimensions(),
        "dimension mismatch"
    );
    let mut new = source.clone();
    composite(&mut new, (0, 0), &source, &mask, &old);
    let mut sum = [0.; 2];
    let mut pairs = 0;
    let mut outside = 0;
    let mut core = 0;
    for (x, y, a) in mask.enumerate_pixels() {
        let p = (x, y);
        if a[0] == 0 {
            outside += usize::from(new[p] != source[p]);
        } else if a[0] == 255 {
            core += usize::from(old[p] != new[p]);
        }
        for q in [(x + 1, y), (x, y + 1)] {
            if q.0 >= mask.width() || q.1 >= mask.height() || (a[0] == 0) == (mask[q][0] == 0) {
                continue;
            }
            pairs += 1;
            for i in 0..3 {
                let delta = |im: &image::RgbImage| {
                    (im[p][i] as i32 - im[q][i] as i32)
                        - (source[p][i] as i32 - source[q][i] as i32)
                };
                sum[0] += delta(&old).abs() as f64;
                sum[1] += delta(&new).abs() as f64;
            }
        }
    }
    ensure!(pairs > 0, "no mask boundary");
    println!(
        "pairs={pairs} mean absolute change in boundary gradient (RGB): {:.4} -> {:.4}; changed outside: {outside}, changed vs old opaque core: {core}",
        sum[0] / (3. * pairs as f64),
        sum[1] / (3. * pairs as f64)
    );
    Ok(())
}

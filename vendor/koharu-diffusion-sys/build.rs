use std::{env, path::Path};

use anyhow::Result;
use koharu_bindgen::Generator;

const LIBRARY_NAME: &str = "stable-diffusion";
const HEADER: &str = "include/stable-diffusion.h";

fn main() -> Result<()> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={HEADER}");
    generate_bindings(Path::new(&env::var("OUT_DIR")?))
}

fn generate_bindings(out_dir: &Path) -> Result<()> {
    Generator::from_header(HEADER, LIBRARY_NAME)
        .with_bindgen(|builder| {
            builder
                .allowlist_file(r".*[\\/]stable-diffusion\.h")
                .prepend_enum_name(false)
                .layout_tests(false)
        })
        .write_to_file(out_dir.join("bindings.rs"))
}

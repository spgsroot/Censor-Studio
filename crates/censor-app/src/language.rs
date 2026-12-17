use std::{fs, io, path::Path};
use censor_core::locale::{russian, set_russian};

fn read(path: &Path) -> bool {
    fs::read_to_string(path).is_ok_and(|value| value.trim() == "ru")
}

pub fn load() {
    let path = crate::AppConfig::config_path().with_file_name("language.txt");
    set_russian(read(&path));
}

fn save(path: &Path, russian: bool) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    fs::write(path, if russian { "ru" } else { "en" })
}

pub fn switch() -> io::Result<()> {
    let next = !russian();
    set_russian(next);
    save(&crate::AppConfig::config_path().with_file_name("language.txt"), next)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preference_round_trip_and_english_fallback() {
        let dir = std::env::temp_dir().join(format!("censor-lang-{}", std::process::id()));
        let path = dir.join("language.txt");
        assert!(!read(&path));
        save(&path, true).unwrap();
        assert!(read(&path));
        save(&path, false).unwrap();
        assert!(!read(&path));
        fs::write(&path, "unknown").unwrap();
        assert!(!read(&path));
        fs::remove_file(path).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}

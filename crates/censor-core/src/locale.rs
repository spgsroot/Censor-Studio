//! Process-wide UI language. CLI and stdio MCP default to English; the GUI
//! sets this before creating its views. Download tasks read it on each update.
use std::sync::atomic::{AtomicBool, Ordering};

static RUSSIAN: AtomicBool = AtomicBool::new(false);

pub fn russian() -> bool {
    RUSSIAN.load(Ordering::Relaxed)
}

pub fn set_russian(value: bool) {
    RUSSIAN.store(value, Ordering::Relaxed);
}

#[macro_export]
macro_rules! tr {
    ($en:literal, $ru:literal $(,)?) => {
        if $crate::locale::russian() { $ru } else { $en }
    };
}

#[macro_export]
macro_rules! tf {
    ($en:literal, $ru:literal $(, $arg:expr)* $(,)?) => {
        if $crate::locale::russian() {
            format!($ru $(, $arg)*)
        } else {
            format!($en $(, $arg)*)
        }
    };
}

#[cfg(test)]
mod tests {
    #[test]
    fn default_messages_keep_paths_and_numbers() {
        let path = "Проверка МБ.png";
        assert_eq!(tr!("Downloading", "Загрузка"), "Downloading");
        assert_eq!(tf!("{path}: {} MB", "{path}: {} МБ", 42), "Проверка МБ.png: 42 MB");
    }
}

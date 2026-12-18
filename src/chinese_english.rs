use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use regex::escape;

use crate::decks::{DeckDefinition, DeckItem, DeckMode, MultiSampleSpec};

pub const DEFAULT_SOURCE_DIR: &str = r"D:\Assets\英语单词";
pub const PARENT_DECK_ID: &str = "chinese-to-english";
pub const PARENT_DECK_NAME: &str = "汉译英";

pub fn source_dir() -> PathBuf {
    std::env::var_os("ENGLISHPRACTICE_CHINESE_ENGLISH_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_SOURCE_DIR))
}

pub fn parent_deck() -> DeckDefinition {
    DeckDefinition {
        asset_root: PathBuf::new(),
        schema_version: 1,
        id: PARENT_DECK_ID.into(),
        name: PARENT_DECK_NAME.into(),
        description: "选择 TXT 词组练习中文和英文".into(),
        order: 10_000,
        mode: DeckMode::ChineseToEnglish,
        sample_spec: MultiSampleSpec::default(),
        generator_system_prompt: String::new(),
        generator_user_prompt: String::new(),
        generator_system_prompt_file: None,
        generator_user_prompt_file: None,
        system_prompt: String::new(),
        user_prompt: String::new(),
        system_prompt_file: None,
        user_prompt_file: None,
        requirements_file: None,
        items: Vec::new(),
    }
}

fn stable_id(name: &str) -> String {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in name.to_lowercase().bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("chinese-to-english-{hash:016x}")
}

pub fn load_categories(source: &Path) -> Result<Vec<DeckDefinition>> {
    let entries =
        fs::read_dir(source).with_context(|| format!("无法读取词组目录 {}", source.display()))?;
    let mut files = entries
        .filter_map(std::result::Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("txt"))
        })
        .collect::<Vec<_>>();
    files.sort();

    let mut decks = Vec::new();
    for path in files {
        let name = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("词组")
            .to_owned();
        let contents = fs::read_to_string(&path)
            .with_context(|| format!("无法读取词组文件 {}", path.display()))?;
        let mut items: Vec<DeckItem> = Vec::new();
        let mut item_indexes = std::collections::HashMap::<String, usize>::new();
        for raw in contents.lines() {
            let Some((prompt, answer)) = raw.split_once(',') else {
                continue;
            };
            let prompt = prompt.trim();
            let answer = answer.trim();
            if prompt.is_empty() || answer.is_empty() {
                continue;
            }
            if let Some(&index) = item_indexes.get(prompt) {
                items[index].add_runtime_answer(answer);
                continue;
            }
            item_indexes.insert(prompt.to_owned(), items.len());
            items.push(DeckItem::runtime(
                prompt.to_owned(),
                name.clone(),
                answer.to_owned(),
                vec![format!("(?i){}", escape(answer))],
            ));
        }
        if items.is_empty() {
            continue;
        }
        decks.push(DeckDefinition {
            asset_root: path.parent().unwrap_or(source).to_path_buf(),
            schema_version: 1,
            id: stable_id(&name),
            name: name.clone(),
            description: format!("{} 个词条", items.len()),
            order: 0,
            mode: DeckMode::ChineseToEnglish,
            sample_spec: MultiSampleSpec::default(),
            generator_system_prompt: String::new(),
            generator_user_prompt: String::new(),
            generator_system_prompt_file: None,
            generator_user_prompt_file: None,
            system_prompt: String::new(),
            user_prompt: String::new(),
            system_prompt_file: None,
            user_prompt_file: None,
            requirements_file: None,
            items,
        });
    }
    Ok(decks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_each_txt_as_an_offline_category() {
        let temp = tempfile::tempdir().unwrap();
        fs::write(
            temp.path().join("交通.txt"),
            "公共汽车,bus\n地铁,subway\n地铁,metro\n坏行\n",
        )
        .unwrap();
        fs::write(temp.path().join("empty.txt"), "\nno comma\n").unwrap();
        let decks = load_categories(temp.path()).unwrap();
        assert_eq!(decks.len(), 1);
        assert_eq!(decks[0].name, "交通");
        assert_eq!(decks[0].items.len(), 2);
        assert_eq!(decks[0].items[0].prompt, "公共汽车");
        assert_eq!(decks[0].items[0].canonical_name, "bus");
        assert!(decks[0].items[0].matches_answer("BUS").is_some());
        assert!(decks[0].items[0].matches_answer("not bus").is_none());
        assert_eq!(decks[0].items[1].aliases, vec!["metro"]);
        assert!(decks[0].items[1].matches_answer("METRO").is_some());
    }
}

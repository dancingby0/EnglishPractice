//! Installation of data-only ZIP packs. A validated pack becomes visible by a same-volume rename.

use anyhow::{bail, ensure, Context, Result};
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use crate::decks::{load_catalog, read_deck, DeckDefinition};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportConflictPolicy {
    Skip,
    Overwrite,
    Incremental,
}

pub fn pack_deck_id(archive_path: &Path) -> Result<String> {
    let file = File::open(archive_path).context("无法打开词组 ZIP")?;
    ensure!(file.metadata()?.len() <= MAX_ARCHIVE, "ZIP 超过 128 MiB");
    let mut archive = zip::ZipArchive::new(file).context("文件不是可读取的 ZIP")?;
    ensure!(archive.len() <= MAX_ENTRIES, "ZIP 文件数超过 {MAX_ENTRIES}");
    let mut deck = archive
        .by_name("deck.json")
        .context("ZIP 根目录必须包含 deck.json")?;
    ensure!(deck.size() <= MAX_TEXT, "deck.json 超过 2 MiB");
    let mut raw = String::new();
    deck.read_to_string(&mut raw)?;
    let value: serde_json::Value = serde_json::from_str(raw.trim_start_matches('\u{feff}'))
        .context("deck.json 不是有效 JSON")?;
    let id = value
        .get("id")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .context("deck.json 缺少有效 id")?;
    Ok(id.to_owned())
}

const MAX_ENTRIES: usize = 4096;
const MAX_ARCHIVE: u64 = 128 * 1024 * 1024;
const MAX_TOTAL: u64 = 256 * 1024 * 1024;
const MAX_ENTRY: u64 = 16 * 1024 * 1024;
const MAX_TEXT: u64 = 2 * 1024 * 1024;

fn merge_deck_json(existing: &DeckDefinition, incoming: &DeckDefinition) -> DeckDefinition {
    let mut merged = incoming.clone();
    let mut items = existing.items.clone();
    for item in &incoming.items {
        match items.iter_mut().find(|old| old.prompt == item.prompt) {
            Some(old) => *old = item.clone(),
            None => items.push(item.clone()),
        }
    }
    merged.items = items;
    merged
}

fn merge_pack_files(existing_root: &Path, incoming_root: &Path, destination: &Path) -> Result<()> {
    copy_pack_files(existing_root, destination, false)?;
    copy_pack_files(incoming_root, destination, true)?;
    Ok(())
}

fn copy_pack_files(source: &Path, destination: &Path, skip_manifest: bool) -> Result<()> {
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let from = entry.path();
        let to = destination.join(entry.file_name());
        if from.is_dir() {
            fs::create_dir_all(&to)?;
            copy_pack_files(&from, &to, skip_manifest)?;
        } else if !skip_manifest || from.strip_prefix(source).ok() != Some(Path::new("deck.json")) {
            if let Some(parent) = to.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::copy(from, to)?;
        }
    }
    Ok(())
}

fn replace_installed_directory(source: &Path, target: &Path) -> Result<()> {
    let parent = target.parent().context("词组安装目录缺少父目录")?;
    let backup = tempfile::Builder::new()
        .prefix(".replace-")
        .tempdir_in(parent)?;
    let backup_path = backup.path().join("previous");
    fs::rename(target, &backup_path)?;
    if let Err(error) = fs::rename(source, target) {
        let restore = fs::rename(&backup_path, target);
        return Err(error).context(match restore {
            Ok(()) => "无法安装新词组，已恢复原版本".to_string(),
            Err(restore_error) => format!("无法安装新词组，恢复原版本也失败：{restore_error}"),
        });
    }
    fs::remove_dir_all(backup_path)?;
    Ok(())
}

fn collect_pack_files(root: &Path, current: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(current)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_pack_files(root, &path, files)?;
        } else if path.is_file() {
            files.push(path.strip_prefix(root)?.to_path_buf());
        }
    }
    Ok(())
}

/// Exports one installed deck directory without modifying the installed pack.
pub fn export_pack(deck: &DeckDefinition, destination: &Path) -> Result<()> {
    ensure!(deck.asset_root.is_dir(), "词组尚未安装，无法导出");
    let root = deck.asset_root.canonicalize()?;
    let destination = destination.to_path_buf();
    ensure!(
        destination.extension().and_then(|ext| ext.to_str()) == Some("zip"),
        "导出文件必须使用 .zip 扩展名"
    );
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    let temporary =
        tempfile::NamedTempFile::new_in(destination.parent().unwrap_or_else(|| Path::new(".")))?;
    let mut zip = zip::ZipWriter::new(temporary);
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    let mut files = Vec::new();
    collect_pack_files(&root, &root, &mut files)?;
    files.sort();
    ensure!(
        files.iter().any(|path| path == Path::new("deck.json")),
        "安装词组缺少 deck.json"
    );
    for relative in files {
        let name = relative.to_string_lossy().replace('\\', "/");
        zip.start_file(&name, options)?;
        zip.write_all(&fs::read(root.join(relative))?)?;
    }
    let temporary = zip.finish()?;
    temporary
        .persist(&destination)
        .map_err(|error| error.error)
        .with_context(|| format!("无法写入导出文件：{}", destination.display()))?;
    Ok(())
}

/// Removes an installed pack directory. Only directories directly under the
/// pack or legacy resource root are accepted.
pub fn uninstall_pack(deck: &DeckDefinition, packs_dir: &Path, resources_dir: &Path) -> Result<()> {
    let root = &deck.asset_root;
    let inside_install_root = root
        .parent()
        .is_some_and(|parent| parent == packs_dir || parent == resources_dir);
    ensure!(
        inside_install_root,
        "只能删除已安装的词组包目录：{}",
        root.display()
    );
    ensure!(
        root.join("deck.json").is_file(),
        "词组目录缺少 deck.json：{}",
        root.display()
    );
    fs::remove_dir_all(root).with_context(|| format!("无法删除词组包目录：{}", root.display()))?;
    Ok(())
}

/// Exports a deck that has no installed directory, such as a TXT category.
/// Only `deck.json` is written; reference regexes are omitted so answers are
/// rebuilt from `canonical_name` and `aliases` when the pack is imported.
pub fn export_pack_definition(deck: &DeckDefinition, destination: &Path) -> Result<()> {
    ensure!(
        destination.extension().and_then(|ext| ext.to_str()) == Some("zip"),
        "导出文件必须使用 .zip 扩展名"
    );
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut export = deck.clone();
    for item in &mut export.items {
        if !item.canonical_name.is_empty() {
            item.reference_answers.clear();
        }
    }
    let bytes = serde_json::to_vec_pretty(&export)?;
    let temporary =
        tempfile::NamedTempFile::new_in(destination.parent().unwrap_or_else(|| Path::new(".")))?;
    let mut zip = zip::ZipWriter::new(temporary);
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    zip.start_file("deck.json", options)?;
    zip.write_all(&bytes)?;
    let temporary = zip.finish()?;
    temporary
        .persist(destination)
        .map_err(|error| error.error)
        .with_context(|| format!("无法写入导出文件：{}", destination.display()))?;
    Ok(())
}

fn safe_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment.len() <= 80
        && !segment.starts_with('.')
        && !segment.ends_with('.')
        && segment
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        && !matches!(
            segment
                .split('.')
                .next()
                .unwrap()
                .to_ascii_uppercase()
                .as_str(),
            "CON"
                | "PRN"
                | "AUX"
                | "NUL"
                | "COM0"
                | "COM1"
                | "COM2"
                | "COM3"
                | "COM4"
                | "COM5"
                | "COM6"
                | "COM7"
                | "COM8"
                | "COM9"
                | "LPT0"
                | "LPT1"
                | "LPT2"
                | "LPT3"
                | "LPT4"
                | "LPT5"
                | "LPT6"
                | "LPT7"
                | "LPT8"
                | "LPT9"
        )
}

fn entry_path(name: &str, directory: bool) -> Result<PathBuf> {
    let name = if directory {
        name.strip_suffix('/').unwrap_or(name)
    } else {
        name
    };
    ensure!(
        name.len() <= 200 && name.split('/').all(safe_segment),
        "ZIP 中存在不支持的路径：{name:?}"
    );
    Ok(name.split('/').collect())
}

pub fn install_pack(
    archive_path: &Path,
    packs_dir: &Path,
    legacy_resources: Option<&Path>,
) -> Result<DeckDefinition> {
    install_pack_with_policy(
        archive_path,
        packs_dir,
        legacy_resources,
        ImportConflictPolicy::Skip,
    )
}

pub fn install_pack_with_policy(
    archive_path: &Path,
    packs_dir: &Path,
    legacy_resources: Option<&Path>,
    policy: ImportConflictPolicy,
) -> Result<DeckDefinition> {
    let archive = File::open(archive_path).context("无法打开词组 ZIP")?;
    ensure!(archive.metadata()?.len() <= MAX_ARCHIVE, "ZIP 超过 128 MiB");
    let mut archive = zip::ZipArchive::new(archive).context("文件不是可读取的 ZIP")?;
    ensure!(archive.len() <= MAX_ENTRIES, "ZIP 文件数超过 {MAX_ENTRIES}");
    fs::create_dir_all(packs_dir).context("无法创建词组包目录")?;
    let staging = tempfile::Builder::new()
        .prefix(".import-")
        .tempdir_in(packs_dir)?;
    let payload = staging.path().join("payload");
    fs::create_dir(&payload)?;
    let mut names = HashSet::new();
    let mut total = 0;
    for index in 0..archive.len() {
        let mut entry = archive.by_index(index)?;
        let directory = entry.is_dir();
        let name = entry.name();
        let relative = entry_path(name, directory)?;
        ensure!(
            names.insert(name.trim_end_matches('/').to_ascii_lowercase()),
            "ZIP 包含重复路径：{name}"
        );
        if !directory {
            let target = payload.join(&relative);
            if target.try_exists()? {
                bail!("ZIP 文件路径与已有目录冲突：{name}");
            }
        }
        if let Some(mode) = entry.unix_mode() {
            let file_type = mode & 0o170000;
            ensure!(
                file_type == 0 || file_type == if directory { 0o040000 } else { 0o100000 },
                "ZIP 只接受普通文件和目录"
            );
        }
        let path = payload.join(&relative);
        if directory {
            fs::create_dir_all(path)?;
            continue;
        }
        let limit = match relative.extension().and_then(|s| s.to_str()) {
            Some("json" | "txt" | "md") => MAX_TEXT,
            Some("jpg" | "jpeg" | "ogg") => MAX_ENTRY,
            _ => bail!("ZIP 只接受 JSON、TXT、MD、JPEG 和 OGG 文件：{name}"),
        }
        .min(MAX_TOTAL - total);
        let declared = entry.size();
        ensure!(declared <= limit, "ZIP 解压大小超过限制：{name}");
        fs::create_dir_all(path.parent().unwrap())?;
        let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
        let written = io::copy(&mut entry.by_ref().take(limit + 1), &mut file)?;
        ensure!(written == declared, "ZIP 实际解压大小与声明不符");
        total += written;
    }

    let mut deck = read_deck(&payload.join("deck.json"), &payload)
        .context("ZIP 根目录必须包含有效的 deck.json")?;
    ensure!(
        safe_segment(&deck.id)
            && deck
                .id
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_')),
        "包 ID 只能使用小写字母、数字、连字符和下划线"
    );
    for image in deck.items.iter().filter_map(|item| item.image.as_ref()) {
        let path = deck.asset_path(&image.path)?;
        crate::decks::decode_deck_image(&path)
            .with_context(|| format!("图片无法读取：{}", image.path.display()))?;
    }
    for audio in deck.items.iter().filter_map(|item| item.audio.as_ref()) {
        deck.asset_path(Path::new(audio))
            .with_context(|| format!("发音文件无法读取：{audio}"))?;
    }
    let target = packs_dir.join(&deck.id);
    let installed_exists = target.try_exists()?;
    let exists = installed_exists
        || load_catalog(packs_dir, legacy_resources)
            .decks
            .iter()
            .any(|existing| existing.id == deck.id);
    if exists && !installed_exists {
        match policy {
            ImportConflictPolicy::Skip => bail!("已存在同 ID 的词组：{}", deck.id),
            ImportConflictPolicy::Overwrite => {
                fs::rename(&payload, &target).context("无法将验证后的词组移动至安装目录")?;
            }
            ImportConflictPolicy::Incremental => {
                let existing = load_catalog(packs_dir, legacy_resources)
                    .decks
                    .into_iter()
                    .find(|existing| existing.id == deck.id)
                    .context("找不到已有词组")?;
                let merged = merge_deck_json(&existing, &deck);
                let combined = staging.path().join("combined");
                fs::create_dir(&combined)?;
                merge_pack_files(&existing.asset_root, &payload, &combined)?;
                fs::write(
                    combined.join("deck.json"),
                    serde_json::to_vec_pretty(&merged)?,
                )?;
                fs::rename(&combined, &target).context("无法迁移增量合并后的词组")?;
            }
        }
    } else if exists {
        match policy {
            ImportConflictPolicy::Skip => bail!("已存在同 ID 的词组：{}", deck.id),
            ImportConflictPolicy::Overwrite => {
                replace_installed_directory(&payload, &target)
                    .with_context(|| format!("无法覆盖词组：{}", deck.id))?;
            }
            ImportConflictPolicy::Incremental => {
                let existing = read_deck(&target.join("deck.json"), &target)?;
                let merged = merge_deck_json(&existing, &deck);
                let combined = staging.path().join("combined");
                fs::create_dir(&combined)?;
                merge_pack_files(&target, &payload, &combined)?;
                fs::write(
                    combined.join("deck.json"),
                    serde_json::to_vec_pretty(&merged)?,
                )?;
                replace_installed_directory(&combined, &target)
                    .with_context(|| format!("无法增量更新词组：{}", deck.id))?;
            }
        }
    } else {
        fs::rename(&payload, &target).context("无法将验证后的词组移动至安装目录")?;
    }
    deck.asset_root = target;
    Ok(deck)
}

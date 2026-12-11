//! Installation of data-only ZIP packs. A validated pack becomes visible by a same-volume rename.

use anyhow::{bail, ensure, Context, Result};
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use crate::decks::{load_catalog, read_deck, DeckDefinition};

const MAX_ENTRIES: usize = 4096;
const MAX_ARCHIVE: u64 = 128 * 1024 * 1024;
const MAX_TOTAL: u64 = 256 * 1024 * 1024;
const MAX_ENTRY: u64 = 16 * 1024 * 1024;
const MAX_TEXT: u64 = 2 * 1024 * 1024;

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
            Some("jpg" | "jpeg") => MAX_ENTRY,
            _ => bail!("ZIP 只接受 JSON、TXT、MD 和 JPEG 文件：{name}"),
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
    let target = packs_dir.join(&deck.id);
    ensure!(
        !target.try_exists()?
            && !load_catalog(packs_dir, legacy_resources)
                .decks
                .iter()
                .any(|existing| existing.id == deck.id),
        "已存在同 ID 的词组：{}",
        deck.id
    );
    fs::rename(&payload, &target).context("无法将验证后的词组移动至安装目录")?;
    deck.asset_root = target;
    Ok(deck)
}

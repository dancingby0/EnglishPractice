//! Runtime definitions for data-only practice decks.

use std::collections::HashSet;
use std::fs;
use std::path::{Component, Path, PathBuf};

use anyhow::{bail, Context, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};

pub const DEFAULT_DECK_ID: &str = "punctuation";
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DeckMode {
    #[default]
    SingleSymbol,
    MathExpression,
    EmotionQuiz,
    GroupedVocabulary,
    ChineseToEnglish,
    ImageVocabulary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultiSampleSpec {
    #[serde(default = "default_min_targets")]
    pub min_targets: usize,
    #[serde(default = "default_max_targets")]
    pub max_targets: usize,
}

fn default_min_targets() -> usize {
    2
}

fn default_max_targets() -> usize {
    3
}

impl Default for MultiSampleSpec {
    fn default() -> Self {
        Self {
            min_targets: 2,
            max_targets: 3,
        }
    }
}

fn default_true() -> bool {
    true
}

/// Common trait allowing the forgetting-curve scheduler to operate over both static
/// Dynamically loaded deck items or other implementations of the same interface.
pub trait PracticeItem {
    fn item_key(&self) -> &str;
    fn canonical_answer(&self) -> &str;
}

fn split_leading_inline_flags(pattern: &str) -> (&str, &str) {
    let trimmed = pattern.trim();
    if let Some(after_open) = trimmed.strip_prefix("(?") {
        if let Some(close_idx) = after_open.find(')') {
            let flags = &after_open[..close_idx];
            if !flags.is_empty()
                && !flags.contains(':')
                && flags
                    .chars()
                    .all(|c| matches!(c, 'i' | 'm' | 's' | 'u' | 'U' | 'x' | 'R' | '-'))
            {
                let flag_prefix = &trimmed[..2 + close_idx + 1];
                let body = &trimmed[2 + close_idx + 1..];
                return (flag_prefix, body);
            }
        }
    }
    ("", trimmed)
}

/// Validates `pattern` as a standard Rust regex first (preserving exact error diagnostics)
/// and compiles a full-string matcher (`\A(?:...)\z`), hoisting any leading inline flags
/// such as `(?i)` so patterns like `(?i)^comma$` or `(?i)slash|solidus` match the entire input.
pub fn compile_full_match_regex(pattern: &str) -> std::result::Result<Regex, regex::Error> {
    Regex::new(pattern)?;
    let (flags, body) = split_leading_inline_flags(pattern);
    Regex::new(&format!(r"{flags}\A(?:{body})\z"))
}

fn normalize_answer_whitespace(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeckImage {
    pub path: PathBuf,
    pub title: String,
    pub source_url: String,
    pub creator: String,
    pub license: String,
    pub license_url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeckItem {
    #[serde(alias = "symbol")]
    pub prompt: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub display_label: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub category: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub latex: String,
    #[serde(default = "default_true")]
    pub default_selected: bool,
    #[serde(default)]
    pub reference_answers: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub canonical_name: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    /// Other stable item IDs that must never act as distractors for this word.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ambiguous_with: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
    /// IPA phonetic transcription, e.g. `/ˈhæpi/`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phonetic: Option<String>,
    /// Relative path to an OGG pronunciation recording inside the deck package.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<DeckImage>,
    #[serde(skip)]
    compiled_regexes: Vec<Regex>,
}

impl PartialEq for DeckItem {
    fn eq(&self, other: &Self) -> bool {
        self.prompt == other.prompt
            && self.display_label == other.display_label
            && self.category == other.category
            && self.latex == other.latex
            && self.default_selected == other.default_selected
            && self.reference_answers == other.reference_answers
            && self.canonical_name == other.canonical_name
            && self.aliases == other.aliases
            && self.ambiguous_with == other.ambiguous_with
            && self.hint == other.hint
            && self.phonetic == other.phonetic
            && self.audio == other.audio
            && self.image == other.image
    }
}

impl Eq for DeckItem {}

impl DeckItem {
    pub(crate) fn runtime(
        prompt: String,
        category: String,
        canonical_name: String,
        reference_answers: Vec<String>,
    ) -> Self {
        let compiled_regexes = reference_answers
            .iter()
            .filter_map(|pattern| compile_full_match_regex(pattern).ok())
            .collect();
        Self {
            prompt,
            display_label: String::new(),
            category,
            latex: String::new(),
            default_selected: true,
            reference_answers,
            canonical_name,
            aliases: Vec::new(),
            ambiguous_with: Vec::new(),
            hint: None,
            phonetic: None,
            audio: None,
            image: None,
            compiled_regexes,
        }
    }

    pub(crate) fn add_runtime_answer(&mut self, answer: &str) {
        if self.canonical_name.eq_ignore_ascii_case(answer)
            || self
                .aliases
                .iter()
                .any(|alias| alias.eq_ignore_ascii_case(answer))
        {
            return;
        }
        let pattern = format!("(?i){}", regex::escape(answer));
        if let Ok(re) = compile_full_match_regex(&pattern) {
            self.compiled_regexes.push(re);
        }
        self.aliases.push(answer.to_owned());
        self.reference_answers.push(pattern);
    }

    /// Checks whether `user_answer` (after trimming and collapsing consecutive whitespace)
    /// matches any regex in `reference_answers` across the entire answer string.
    /// Returns the matched regex pattern string on the first hit.
    pub fn matches_answer(&self, user_answer: &str) -> Option<&str> {
        let candidate = normalize_answer_whitespace(user_answer);
        if candidate.is_empty() {
            return None;
        }
        if self.compiled_regexes.len() == self.reference_answers.len() {
            for (re, pat) in self.compiled_regexes.iter().zip(&self.reference_answers) {
                if re.is_match(&candidate) {
                    return Some(pat.as_str());
                }
            }
            None
        } else {
            for pat in &self.reference_answers {
                if let Ok(re) = compile_full_match_regex(pat) {
                    if re.is_match(&candidate) {
                        return Some(pat.as_str());
                    }
                }
            }
            None
        }
    }

    /// Formats `reference_answers` as a ` | `-joined string for UI inspection.
    pub fn reference_answers_display(&self) -> String {
        if !self.reference_answers.is_empty() {
            self.reference_answers.join(" | ")
        } else {
            self.canonical_name.clone()
        }
    }

    /// Plain-English reference answer sent to the LLM when local regex matching does not hit.
    /// Deliberately avoids sending regex syntax so the model judges semantic equivalence cleanly.
    pub fn llm_reference_answer(&self) -> &str {
        self.canonical_answer()
    }

    /// Non-spoiler title for UI selector and pre-judgement target badges.
    pub fn display_title(&self) -> &str {
        if !self.display_label.is_empty() {
            &self.display_label
        } else {
            &self.prompt
        }
    }

    /// Case-insensitive substring search across prompt ID, Chinese label, category, LaTeX, English name, and aliases.
    pub fn matches_search_query(&self, query: &str) -> bool {
        let q = query.trim();
        if q.is_empty() {
            return true;
        }
        let q_lower = q.to_lowercase();
        self.prompt.to_lowercase().contains(&q_lower)
            || self.display_label.to_lowercase().contains(&q_lower)
            || self.category.to_lowercase().contains(&q_lower)
            || self.latex.to_lowercase().contains(&q_lower)
            || self.canonical_name.to_lowercase().contains(&q_lower)
            || self
                .aliases
                .iter()
                .any(|a| a.to_lowercase().contains(&q_lower))
    }
}

impl PracticeItem for DeckItem {
    fn item_key(&self) -> &str {
        &self.prompt
    }

    fn canonical_answer(&self) -> &str {
        if !self.canonical_name.is_empty() {
            &self.canonical_name
        } else if let Some(first) = self.reference_answers.first() {
            first.as_str()
        } else {
            ""
        }
    }
}

fn default_schema_version() -> u32 {
    1
}

fn default_order() -> i32 {
    100
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeckDefinition {
    #[serde(skip)]
    pub(crate) asset_root: PathBuf,
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_order")]
    pub order: i32,
    #[serde(default)]
    pub mode: DeckMode,
    #[serde(default)]
    pub sample_spec: MultiSampleSpec,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub generator_system_prompt: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub generator_user_prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generator_system_prompt_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generator_user_prompt_file: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub system_prompt: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub user_prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_prompt_file: Option<String>,
    /// Optional JSON map from emotion-quiz mode keys to per-mode requirements.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requirements_file: Option<String>,
    pub items: Vec<DeckItem>,
}

impl DeckDefinition {
    pub fn is_math_expression(&self) -> bool {
        self.mode == DeckMode::MathExpression
    }

    pub fn item_for(&self, prompt: &str) -> Option<&DeckItem> {
        self.items.iter().find(|item| item.prompt == prompt)
    }

    pub fn canonical_name_for(&self, prompt: &str) -> Option<&str> {
        self.item_for(prompt).map(PracticeItem::canonical_answer)
    }
}

#[derive(Debug, Clone, Default)]
pub struct DeckCatalogLoad {
    pub decks: Vec<DeckDefinition>,
    pub warnings: Vec<String>,
}

pub(crate) fn read_relative_prompt_file(
    base_dir: &Path,
    rel_path: &str,
    deck_id: &str,
    field_name: &str,
) -> Result<String> {
    let rel = Path::new(rel_path);
    if rel.is_absolute()
        || rel.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        bail!("词组 `{deck_id}` 的 {field_name} 必须是安全相对路径：{rel_path}");
    }
    let root = base_dir.canonicalize()?;
    let full_path = root.join(rel).canonicalize()?;
    anyhow::ensure!(
        full_path.starts_with(&root) && full_path.is_file(),
        "提示词必须位于词组目录内"
    );
    let raw = fs::read_to_string(&full_path).with_context(|| {
        format!(
            "读取词组 `{deck_id}` 的提示词文件失败（{field_name}）：{}",
            full_path.display()
        )
    })?;
    let trimmed = raw.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() {
        bail!(
            "词组 `{deck_id}` 的提示词文件为空（{field_name}）：{}",
            full_path.display()
        );
    }
    Ok(trimmed.to_string())
}

fn resolve_deck_prompt(
    inline_prompt: &str,
    prompt_file: Option<&str>,
    origin: &Path,
    deck_id: &str,
    field_name: &str,
) -> Result<String> {
    if !inline_prompt.trim().is_empty() {
        return Ok(inline_prompt.trim().to_owned());
    }
    match prompt_file.map(str::trim).filter(|s| !s.is_empty()) {
        Some(rel) => read_relative_prompt_file(
            origin.parent().unwrap_or_else(|| Path::new(".")),
            rel,
            deck_id,
            field_name,
        ),
        None => Ok(String::new()),
    }
}

pub fn parse_deck_json(raw: &str, origin: &Path) -> Result<DeckDefinition> {
    let cleaned = raw.trim_start_matches('\u{feff}');
    let mut deck: DeckDefinition = serde_json::from_str(cleaned)
        .with_context(|| format!("词组资源 JSON 格式无效：{}", origin.display()))?;

    deck.id = deck.id.trim().to_string();
    deck.name = deck.name.trim().to_string();
    deck.description = deck.description.trim().to_string();

    if deck.schema_version != 1 {
        bail!(
            "不支持词组资源版本 {}：{}",
            deck.schema_version,
            origin.display()
        );
    }
    if deck.id.is_empty() {
        bail!("词组资源缺少有效 id：{}", origin.display());
    }
    if deck.name.is_empty() {
        bail!("词组资源 `{}` 缺少名称：{}", deck.id, origin.display());
    }

    deck.system_prompt = resolve_deck_prompt(
        &deck.system_prompt,
        deck.system_prompt_file.as_deref(),
        origin,
        &deck.id,
        "system_prompt_file",
    )?;
    deck.user_prompt = resolve_deck_prompt(
        &deck.user_prompt,
        deck.user_prompt_file.as_deref(),
        origin,
        &deck.id,
        "user_prompt_file",
    )?;
    if matches!(deck.mode, DeckMode::MathExpression | DeckMode::EmotionQuiz) {
        anyhow::ensure!(
            !deck.system_prompt.is_empty() && !deck.user_prompt.is_empty(),
            "词组 `{}` 缺少模型提示词",
            deck.id
        );
    }
    if deck.is_math_expression() {
        deck.generator_system_prompt = resolve_deck_prompt(
            &deck.generator_system_prompt,
            deck.generator_system_prompt_file.as_deref(),
            origin,
            &deck.id,
            "generator_system_prompt_file",
        )?;
        deck.generator_user_prompt = resolve_deck_prompt(
            &deck.generator_user_prompt,
            deck.generator_user_prompt_file.as_deref(),
            origin,
            &deck.id,
            "generator_user_prompt_file",
        )?;
        anyhow::ensure!(
            !deck.generator_system_prompt.is_empty() && !deck.generator_user_prompt.is_empty(),
            "词组 `{}` 缺少公式生成提示词",
            deck.id
        );
        let min_t = deck.sample_spec.min_targets.max(1);
        let max_t = deck.sample_spec.max_targets.max(min_t);
        deck.sample_spec = MultiSampleSpec {
            min_targets: min_t,
            max_targets: max_t,
        };
    }

    if deck.mode == DeckMode::GroupedVocabulary {
        anyhow::ensure!(
            !deck.system_prompt.is_empty() && !deck.user_prompt.is_empty(),
            "分组词汇 `{}` 缺少出题提示词",
            deck.id
        );
        anyhow::ensure!(
            deck.items
                .iter()
                .all(|item| !item.category.trim().is_empty()
                    && item
                        .hint
                        .as_ref()
                        .is_some_and(|hint| !hint.trim().is_empty())),
            "分组词汇的每个词必须填写 category 和 hint（词义）"
        );
    }

    let mut seen_prompts = HashSet::new();
    let mut sanitized_items = Vec::with_capacity(deck.items.len());
    for (idx, mut item) in deck.items.into_iter().enumerate() {
        let prompt_trimmed = item.prompt.trim().to_string();
        if prompt_trimmed.is_empty() {
            bail!(
                "词组 `{}` 第 {} 个词条存在空的 prompt：{}",
                deck.id,
                idx + 1,
                origin.display()
            );
        }

        if deck.mode == DeckMode::ImageVocabulary {
            let Some(image) = &item.image else {
                bail!("图片词组 {} 的词条 {prompt_trimmed} 缺少图片", deck.id);
            };
            if !image.path.starts_with("images")
                || image
                    .path
                    .components()
                    .any(|part| !matches!(part, Component::Normal(_)))
            {
                bail!("词条 {prompt_trimmed} 的图片路径必须位于资源目录的 images 下");
            }
            let original = image.source_url.is_empty()
                && image.license_url.is_empty()
                && image.license.is_empty();
            if !original
                && ![&image.source_url, &image.license_url]
                    .iter()
                    .all(|url| url.starts_with("https://") || url.starts_with("http://"))
            {
                bail!("词条 {prompt_trimmed} 的图片缺少有效来源或许可证链接");
            }
        }
        let canonical_trimmed = item.canonical_name.trim().to_string();
        let cleaned_aliases: Vec<String> = item
            .aliases
            .into_iter()
            .map(|a| a.trim().to_string())
            .filter(|a| !a.is_empty())
            .collect();

        let mut cleaned_refs: Vec<String> = item
            .reference_answers
            .into_iter()
            .map(|r| r.trim().to_string())
            .filter(|r| !r.is_empty())
            .collect();

        if cleaned_refs.is_empty() && !canonical_trimmed.is_empty() {
            cleaned_refs.push(format!("(?i)^{}$", regex::escape(&canonical_trimmed)));
            for alias in &cleaned_aliases {
                cleaned_refs.push(format!("(?i)^{}$", regex::escape(alias)));
            }
        }

        if cleaned_refs.is_empty() {
            bail!(
                "词组 `{}` 第 {} 个词条（`{prompt_trimmed}`）缺少有效的 reference_answers：{}",
                deck.id,
                idx + 1,
                origin.display()
            );
        }

        let mut compiled = Vec::with_capacity(cleaned_refs.len());
        for (pat_idx, pat) in cleaned_refs.iter().enumerate() {
            let re = compile_full_match_regex(pat).map_err(|err| {
                anyhow::anyhow!(
                    "词组 `{}` 第 {} 个词条（`{prompt_trimmed}`）的第 {} 条参考答案正则无效 `{pat}`：{err}（文件：{}）",
                    deck.id,
                    idx + 1,
                    pat_idx + 1,
                    origin.display()
                )
            })?;
            compiled.push(re);
        }

        if !seen_prompts.insert(prompt_trimmed.clone()) {
            bail!(
                "词组 `{}` 存在重复词条 `{prompt_trimmed}`：{}",
                deck.id,
                origin.display()
            );
        }

        item.prompt = prompt_trimmed;
        item.display_label = item.display_label.trim().to_string();
        item.category = item.category.trim().to_string();
        item.latex = item.latex.trim().to_string();
        item.reference_answers = cleaned_refs;
        item.canonical_name = if canonical_trimmed.is_empty() {
            item.reference_answers.join(" | ")
        } else {
            canonical_trimmed
        };
        item.aliases = cleaned_aliases;
        item.phonetic = item
            .phonetic
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        item.audio = item
            .audio
            .map(|value| value.trim().replace('\\', "/"))
            .filter(|value| !value.is_empty());
        item.compiled_regexes = compiled;
        sanitized_items.push(item);
    }

    if sanitized_items.is_empty() {
        bail!(
            "词组 `{}` 不包含任何可练习词条：{}",
            deck.id,
            origin.display()
        );
    }

    if deck.mode == DeckMode::GroupedVocabulary {
        let mut groups = std::collections::BTreeMap::<&str, Vec<&DeckItem>>::new();
        for item in &sanitized_items {
            groups.entry(&item.category).or_default().push(item);
        }
        for item in &sanitized_items {
            for id in &item.ambiguous_with {
                anyhow::ensure!(
                    id != &item.prompt && sanitized_items.iter().any(|other| &other.prompt == id),
                    "ambiguous_with 必须引用其他有效词条：{id}"
                );
            }
            anyhow::ensure!(
                sanitized_items
                    .iter()
                    .filter(|other| crate::grouped_vocabulary::can_contrast(item, other))
                    .count()
                    >= 3,
                "词条 {} 缺少三个可用的错误选项",
                item.prompt
            );
        }
        for (category, items) in groups {
            anyhow::ensure!(
                (2..=30).contains(&items.len()),
                "分组 `{category}` 必须包含 2–30 个词"
            );
            for item in &items {
                anyhow::ensure!(
                    item.matches_answer(&item.canonical_name).is_some(),
                    "词条 {} 的 canonical_name 必须匹配参考答案",
                    item.prompt
                );
                for other in &items {
                    if item.prompt != other.prompt {
                        anyhow::ensure!(
                            std::iter::once(&other.canonical_name)
                                .chain(&other.aliases)
                                .all(|answer| item.matches_answer(answer).is_none()),
                            "分组 `{category}` 中的词条答案不能重叠"
                        );
                    }
                }
            }
        }
    }
    deck.items = sanitized_items;
    Ok(deck)
}

pub(crate) fn read_deck(path: &Path, asset_root: &Path) -> Result<DeckDefinition> {
    let raw =
        fs::read_to_string(path).with_context(|| format!("无法读取词组文件 {}", path.display()))?;
    let mut deck = parse_deck_json(&raw, path)?;
    deck.asset_root = asset_root.to_path_buf();
    for image in deck.items.iter().filter_map(|item| item.image.as_ref()) {
        deck.asset_path(&image.path)?;
    }
    for audio in deck.items.iter().filter_map(|item| item.audio.as_ref()) {
        let path = deck.asset_path(Path::new(audio))?;
        anyhow::ensure!(
            path.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("ogg")),
            "发音文件必须是 OGG：{audio}"
        );
    }
    Ok(deck)
}

impl DeckDefinition {
    pub fn asset_path(&self, relative: &Path) -> Result<PathBuf> {
        anyhow::ensure!(
            !relative.as_os_str().is_empty()
                && relative
                    .components()
                    .all(|c| matches!(c, Component::Normal(_))),
            "资源必须使用包内相对路径"
        );
        let root = self.asset_root.canonicalize()?;
        let path = root
            .join(relative)
            .canonicalize()
            .with_context(|| format!("找不到资源 {}", relative.display()))?;
        anyhow::ensure!(
            path.starts_with(root) && path.is_file(),
            "资源文件必须位于词组目录内"
        );
        Ok(path)
    }
}

fn collect_json_files_in_dir(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut local_paths: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| !n.starts_with('.'))
                && p.extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        })
        .collect();
    local_paths.sort();
    out.extend(local_paths);
}

/// Loads installed packs first, then optionally a legacy loose resource directory.
pub fn load_decks_from_dir(legacy_resources: &Path) -> DeckCatalogLoad {
    load_catalog(Path::new(""), Some(legacy_resources))
}

pub fn load_catalog(packs_dir: &Path, legacy_resources: Option<&Path>) -> DeckCatalogLoad {
    let mut candidates = Vec::new();
    if !packs_dir.as_os_str().is_empty() {
        if let Ok(entries) = fs::read_dir(packs_dir) {
            let mut dirs: Vec<_> = entries
                .flatten()
                .filter(|entry| {
                    entry.file_type().is_ok_and(|kind| kind.is_dir())
                        && !entry.file_name().to_string_lossy().starts_with('.')
                })
                .map(|entry| entry.path())
                .collect();
            dirs.sort();
            candidates.extend(dirs.into_iter().map(|dir| (dir.join("deck.json"), dir)));
        }
    }
    if let Some(root) = legacy_resources {
        let mut files = Vec::new();
        collect_json_files_in_dir(&root.join("decks"), &mut files);
        collect_json_files_in_dir(root, &mut files);
        candidates.extend(files.into_iter().map(|path| (path, root.to_owned())));
    }
    let mut load = DeckCatalogLoad::default();
    let mut seen_ids = HashSet::new();
    for (path, root) in candidates {
        match read_deck(&path, &root) {
            Ok(deck) if seen_ids.insert(deck.id.clone()) => load.decks.push(deck),
            Ok(deck) => load.warnings.push(format!(
                "跳过重复词组 id `{}`（文件：{}）",
                deck.id,
                path.display()
            )),
            Err(err) => load.warnings.push(format!("{err:#}")),
        }
    }
    load.decks
        .sort_by(|a, b| a.order.cmp(&b.order).then_with(|| a.id.cmp(&b.id)));
    load
}

pub(crate) fn decode_deck_image(path: &Path) -> Result<image::RgbaImage> {
    let mut reader = image::ImageReader::open(path)?.with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(4096);
    limits.max_image_height = Some(4096);
    limits.max_alloc = Some(128 * 1024 * 1024);
    reader.limits(limits);
    Ok(reader.decode()?.into_rgba8())
}

//! Generation and validation for locally graded emotion quizzes.

use anyhow::{bail, Context, Result};
use rand::seq::SliceRandom;
use serde::Deserialize;

use crate::ai_judge::{
    call_chat_completions, render_prompt_single_pass, strip_markdown_json_fence,
};
use crate::config::RuntimePaths;
use crate::decks::{DeckDefinition, DeckItem};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EmotionQuizMode {
    #[default]
    Situation,
    ReverseSituation,
    Definition,
    ReverseDefinition,
    Listening,
    Learn,
    WriteDefinition,
    ContextSentence,
}

impl EmotionQuizMode {
    /// The four model-generated choice modes. Kept separate from the listening
    /// mode so existing generation tests and offline dictation stay distinct.
    pub const ALL: [Self; 4] = [
        Self::Situation,
        Self::ReverseSituation,
        Self::Definition,
        Self::ReverseDefinition,
    ];

    pub const ALL_UI: [Self; 8] = [
        Self::Situation,
        Self::ReverseSituation,
        Self::Definition,
        Self::ReverseDefinition,
        Self::Listening,
        Self::Learn,
        Self::WriteDefinition,
        Self::ContextSentence,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Situation => "情境选择",
            Self::ReverseSituation => "情境反选择",
            Self::Definition => "定义选择",
            Self::ReverseDefinition => "定义反选择",
            Self::Listening => "听发音写单词",
            Self::Learn => "认识单词",
            Self::WriteDefinition => "填写定义",
            Self::ContextSentence => "情境造句",
        }
    }

    /// Key used to look up the per-mode requirement in `requirements_file`.
    pub fn key(self) -> &'static str {
        match self {
            Self::Situation => "situation",
            Self::ReverseSituation => "reverse_situation",
            Self::Definition => "definition",
            Self::ReverseDefinition => "reverse_definition",
            Self::Listening => "listening",
            Self::Learn => "learn",
            Self::WriteDefinition => "write_definition",
            Self::ContextSentence => "context_sentence",
        }
    }

    fn fixed_stem(self, word: &str) -> Option<String> {
        match self {
            Self::ReverseSituation => Some(format!(
                "Which situation best fits the meaning and use of ‘{word}’?"
            )),
            Self::ReverseDefinition => Some(format!("Which definition best matches ‘{word}’?")),
            _ => None,
        }
    }
}

const CAMBRIDGE_BASE: &str = "https://dictionary.cambridge.org/dictionary/english/";

/// Builds the Cambridge Dictionary URL for a word or phrase.
/// Spaces separate words and become hyphens; other reserved characters are percent-encoded.
pub fn cambridge_dictionary_url(word: &str) -> String {
    let slug = word
        .split_whitespace()
        .map(|part| {
            let mut encoded = String::new();
            for ch in part.chars() {
                if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_') {
                    encoded.push(ch);
                } else if matches!(ch, '\'' | '\u{2019}') {
                    encoded.push('-');
                } else {
                    let mut buffer = [0u8; 4];
                    for byte in ch.encode_utf8(&mut buffer).as_bytes() {
                        encoded.push_str(&format!("%{byte:02X}"));
                    }
                }
            }
            encoded
        })
        .collect::<Vec<_>>()
        .join("-");
    format!("{CAMBRIDGE_BASE}{slug}")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmotionTrainingMode {
    #[default]
    Random,
    Grouped,
}

impl EmotionTrainingMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Random => "随机训练",
            Self::Grouped => "按组训练",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Grouped => "grouped",
        }
    }

    pub fn from_db(value: &str) -> Self {
        match value {
            "grouped" => Self::Grouped,
            _ => Self::Random,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmotionGroupState {
    pub mode: EmotionTrainingMode,
    pub group_size: usize,
    pub groups: Vec<Vec<String>>,
    pub current_group: usize,
}

impl Default for EmotionGroupState {
    fn default() -> Self {
        Self {
            mode: EmotionTrainingMode::Random,
            group_size: 20,
            groups: Vec::new(),
            current_group: 0,
        }
    }
}

/// Shuffles all prompts and splits them into groups of `group_size`, with the last group taking the remainder.
pub fn build_emotion_groups(items: &[DeckItem], group_size: usize) -> Vec<Vec<String>> {
    let mut prompts: Vec<String> = items.iter().map(|item| item.prompt.clone()).collect();
    prompts.shuffle(&mut rand::thread_rng());
    prompts
        .chunks(group_size.max(1))
        .map(|chunk| chunk.to_vec())
        .collect()
}

/// Checks that `groups` contain every deck prompt exactly once and no unknown prompts.
pub fn emotion_groups_valid(groups: &[Vec<String>], deck: &DeckDefinition) -> bool {
    if groups.is_empty() || deck.items.is_empty() {
        return false;
    }
    let expected: std::collections::HashSet<&str> =
        deck.items.iter().map(|item| item.prompt.as_str()).collect();
    let mut seen = std::collections::HashSet::new();
    for group in groups {
        if group.is_empty() {
            return false;
        }
        for prompt in group {
            if !expected.contains(prompt.as_str()) || !seen.insert(prompt.as_str()) {
                return false;
            }
        }
    }
    seen.len() == expected.len()
}

#[derive(Debug, Clone)]
pub struct EmotionQuestion {
    pub stem: String,
    pub options: [String; 4],
    pub correct_index: usize,
    pub listening: bool,
    pub phonetic: Option<String>,
    pub audio: Option<String>,
    pub answer: Option<String>,
}

impl EmotionQuestion {
    /// Builds a local dictation question: play `audio`, type the English word.
    pub fn listening(target: &DeckItem) -> Self {
        Self {
            stem: "听发音，写出对应的英文单词".to_owned(),
            options: std::array::from_fn(|_| String::new()),
            correct_index: 0,
            listening: true,
            phonetic: target.phonetic.clone(),
            audio: target.audio.clone(),
            answer: Some(target.prompt.clone()),
        }
    }
}

#[derive(Deserialize)]
struct GeneratedQuestion {
    #[serde(default)]
    stem: String,
    #[serde(default)]
    correct: String,
    distractors: [String; 3],
}

#[derive(Deserialize)]
struct ModeRequirement {
    mode: String,
    instruction: String,
    #[serde(default)]
    remark: String,
}

fn load_requirements(
    deck: &DeckDefinition,
) -> Result<std::collections::BTreeMap<String, ModeRequirement>> {
    let rel = deck
        .requirements_file
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .with_context(|| format!("情绪词组 `{}` 缺少 requirements_file", deck.id))?;
    let raw = crate::decks::read_relative_prompt_file(
        &deck.asset_root,
        rel,
        &deck.id,
        "requirements_file",
    )?;
    let parsed: std::collections::BTreeMap<String, ModeRequirement> =
        serde_json::from_str(&raw).with_context(|| format!("无法解析题型要求文件 `{rel}`"))?;
    for (key, requirement) in &parsed {
        anyhow::ensure!(
            !requirement.mode.trim().is_empty(),
            "题型要求 `{key}` 的 mode 不能为空"
        );
        anyhow::ensure!(
            !requirement.instruction.trim().is_empty(),
            "题型要求 `{key}` 的 instruction 不能为空"
        );
    }
    Ok(parsed)
}

fn render_emotion_prompt(
    deck: &DeckDefinition,
    target: &DeckItem,
    mode: EmotionQuizMode,
) -> Result<String> {
    let requirements = load_requirements(deck)?;
    let requirement = requirements
        .get(mode.key())
        .with_context(|| format!("题型要求文件缺少 `{}` 的要求", mode.key()))?;
    Ok(render_prompt_single_pass(
        &deck.user_prompt,
        &[
            ("{word}", &target.prompt),
            ("{meaning}", target.llm_reference_answer()),
            ("{mode}", requirement.mode.trim()),
            ("{instruction}", requirement.instruction.trim()),
            ("{remark}", requirement.remark.trim()),
        ],
    ))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmotionScenario {
    pub context: String,
}

#[derive(Deserialize)]
struct GeneratedScenario {
    context: String,
}

pub fn generate_emotion_scenario(
    paths: &RuntimePaths,
    deck: &DeckDefinition,
    target: &DeckItem,
) -> Result<EmotionScenario> {
    let prompt = render_emotion_prompt(deck, target, EmotionQuizMode::ContextSentence)?;
    let system =
        "You create concise English vocabulary practice scenarios. Return only the requested JSON.";
    let content = call_chat_completions(paths, system, &prompt, None)?;
    let parsed: GeneratedScenario = serde_json::from_str(strip_markdown_json_fence(&content))
        .context("模型没有返回情境 JSON")?;
    let context = parsed.context.trim().to_owned();
    anyhow::ensure!(!context.is_empty(), "模型返回的情境不能为空");
    anyhow::ensure!(context.is_ascii(), "模型返回的情境必须使用英文");
    Ok(EmotionScenario { context })
}

pub fn judge_emotion_sentence(
    paths: &RuntimePaths,
    word: &str,
    reference_meaning: &str,
    context: &str,
    answer: &str,
) -> Result<EmotionJudgement> {
    anyhow::ensure!(!answer.trim().is_empty(), "请用英文写一个句子。");
    anyhow::ensure!(answer.trim().is_ascii(), "句子必须使用英文填写。");
    let system = "You are a fair English sentence-writing grader. Judge whether the student's English sentence uses the target word naturally and correctly and fits the given situation. Accept reasonable variation; do not require exact wording. Return only JSON.";
    let prompt = format!(
        "Target word: {word}\nReference meaning: {reference_meaning}\nSituation: {context}\nStudent's sentence: {answer}\nReturn only JSON: {{\"correct\":true,\"reason\":\"brief feedback in English\"}} or {{\"correct\":false,\"reason\":\"brief feedback in English\"}}."
    );
    let content = call_chat_completions(paths, system, &prompt, Some(0.0))?;
    let mut judgement = parse_emotion_judgement(&content)?;
    if judgement.reason.is_empty() {
        judgement.reason = if judgement.correct {
            "Good sentence.".into()
        } else {
            "The sentence does not use the target word appropriately in this situation.".into()
        };
    }
    Ok(judgement)
}

pub fn generate_emotion_question(
    paths: &RuntimePaths,
    deck: &DeckDefinition,
    target: &DeckItem,
    mode: EmotionQuizMode,
) -> Result<EmotionQuestion> {
    let prompt = render_emotion_prompt(deck, target, mode)?;
    let content = call_chat_completions(paths, &deck.system_prompt, &prompt, None)?;
    parse_emotion_question(&content, &target.prompt, mode)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmotionJudgement {
    pub correct: bool,
    pub reason: String,
}

#[derive(Deserialize)]
struct GeneratedJudgement {
    correct: bool,
    #[serde(default)]
    reason: String,
}

fn parse_emotion_judgement(content: &str) -> Result<EmotionJudgement> {
    let parsed: GeneratedJudgement = serde_json::from_str(strip_markdown_json_fence(content))
        .context("模型没有返回包含 correct 和 reason 的判断 JSON")?;
    Ok(EmotionJudgement {
        correct: parsed.correct,
        reason: parsed.reason.trim().to_owned(),
    })
}

/// Grades an English definition using the active pack's write-definition requirements.
pub fn judge_emotion_definition(
    paths: &RuntimePaths,
    deck: &DeckDefinition,
    word: &str,
    reference_meaning: &str,
    answer: &str,
) -> Result<EmotionJudgement> {
    anyhow::ensure!(!answer.trim().is_empty(), "请用英文填写该单词的定义。");
    anyhow::ensure!(answer.trim().is_ascii(), "定义必须使用英文填写。");
    let system = "You are an English vocabulary definition grader. Judge semantic accuracy fairly; accept concise paraphrases that capture the target word's relevant emotion-related sense. The definition must be in English. Return only JSON.";
    let requirements = load_requirements(deck)?;
    let requirement = requirements
        .get(EmotionQuizMode::WriteDefinition.key())
        .context("题型要求文件缺少 `write_definition` 的要求")?;
    let prompt = format!(
        "Target word: {word}\nReference meaning: {reference_meaning}\nInstruction: {}\nGrading notes: {}\nStudent's English definition: {answer}\nDecide whether the student's definition accurately captures the target word's relevant meaning. Do not require exact wording. Return only JSON: {{\"correct\":true,\"reason\":\"brief feedback in English\"}} or {{\"correct\":false,\"reason\":\"brief feedback in English\"}}.",
        requirement.instruction.trim(),
        requirement.remark.trim()
    );
    let content = call_chat_completions(paths, system, &prompt, Some(0.0))?;
    let mut judgement = parse_emotion_judgement(&content)?;
    if !judgement.correct && judgement.reason.is_empty() {
        judgement.reason = "The definition does not accurately capture the target meaning.".into();
    }
    Ok(judgement)
}

pub fn judge_emotion_answer(
    paths: &RuntimePaths,
    stem: &str,
    answer: &str,
) -> Result<EmotionJudgement> {
    let system = "你是英语情绪词判断器。";
    let prompt = format!(
        "题面：{stem}\n用户答案：{answer}\n请直接判断该答案是否符合题意，只返回 JSON 对象：{{\"correct\":true,\"reason\":\"简短理由\"}} 或 {{\"correct\":false,\"reason\":\"简短理由\"}}。"
    );
    let content = call_chat_completions(paths, system, &prompt, Some(0.0))?;
    let mut judgement = parse_emotion_judgement(&content)?;
    if !judgement.correct && judgement.reason.is_empty() {
        judgement.reason = "该答案不符合题意。".to_owned();
    }
    Ok(judgement)
}

pub fn parse_emotion_question(
    content: &str,
    word: &str,
    mode: EmotionQuizMode,
) -> Result<EmotionQuestion> {
    let generated: GeneratedQuestion = serde_json::from_str(strip_markdown_json_fence(content))
        .context("模型没有返回包含一个正确候选和三个错误候选的题目 JSON")?;
    let fixed_stem = mode.fixed_stem(word);
    let correct = generated.correct.trim();
    if fixed_stem.is_none() && !correct.eq_ignore_ascii_case(word) {
        bail!("模型返回的正确候选与目标情绪词不一致");
    }
    let stem = fixed_stem.unwrap_or_else(|| generated.stem.trim().to_owned());
    if stem.is_empty() {
        bail!("模型返回的题干为空");
    }
    let [first, second, third] = generated.distractors.each_ref();
    let mut options = [
        (correct, true),
        (first.trim(), false),
        (second.trim(), false),
        (third.trim(), false),
    ];
    let normalize = |text: &str| {
        text.split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase()
    };
    let mut distinct = std::collections::HashSet::new();
    if options
        .iter()
        .any(|(text, _)| text.is_empty() || !distinct.insert(normalize(text)))
    {
        bail!("模型返回了空白或重复的候选答案");
    }
    options.shuffle(&mut rand::thread_rng());
    let correct_index = options
        .iter()
        .position(|(_, correct)| *correct)
        .expect("one tagged correct option");
    Ok(EmotionQuestion {
        stem,
        options: options.map(|(text, _)| text.to_owned()),
        correct_index,
        listening: false,
        phonetic: None,
        audio: None,
        answer: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decks::{DeckDefinition, DeckItem, DeckMode};

    fn item(prompt: &str) -> DeckItem {
        DeckItem::runtime(
            prompt.to_owned(),
            "情绪".to_owned(),
            prompt.to_owned(),
            Vec::new(),
        )
    }

    fn deck(prompts: &[&str]) -> DeckDefinition {
        DeckDefinition {
            asset_root: std::path::PathBuf::new(),
            schema_version: 1,
            id: "emotion".to_owned(),
            name: "情绪词组".to_owned(),
            description: String::new(),
            order: 0,
            mode: DeckMode::EmotionQuiz,
            sample_spec: Default::default(),
            generator_system_prompt: String::new(),
            generator_user_prompt: String::new(),
            generator_system_prompt_file: None,
            generator_user_prompt_file: None,
            system_prompt: String::new(),
            user_prompt: String::new(),
            system_prompt_file: None,
            user_prompt_file: None,
            requirements_file: None,
            items: prompts.iter().map(|prompt| item(prompt)).collect(),
        }
    }

    #[test]
    fn cambridge_links_encode_words_and_phrases() {
        assert_eq!(
            cambridge_dictionary_url("happy"),
            "https://dictionary.cambridge.org/dictionary/english/happy"
        );
        assert_eq!(
            cambridge_dictionary_url("full of mixed emotions"),
            "https://dictionary.cambridge.org/dictionary/english/full-of-mixed-emotions"
        );
        assert_eq!(
            cambridge_dictionary_url("  self-conscious  "),
            "https://dictionary.cambridge.org/dictionary/english/self-conscious"
        );
        assert_eq!(
            cambridge_dictionary_url("can't"),
            "https://dictionary.cambridge.org/dictionary/english/can-t"
        );
        assert_eq!(
            cambridge_dictionary_url("don’t"),
            "https://dictionary.cambridge.org/dictionary/english/don-t"
        );
        assert_eq!(
            cambridge_dictionary_url("rock & roll"),
            "https://dictionary.cambridge.org/dictionary/english/rock-%26-roll"
        );
        assert_eq!(EmotionQuizMode::Learn.label(), "认识单词");
        assert!(EmotionQuizMode::ALL_UI.contains(&EmotionQuizMode::Learn));
    }

    #[test]
    fn groups_cover_every_prompt_with_remainder() {
        let deck = deck(&["a", "b", "c", "d", "e"]);
        let groups = build_emotion_groups(&deck.items, 2);
        assert_eq!(
            groups.iter().map(Vec::len).collect::<Vec<_>>(),
            vec![2, 2, 1]
        );
        assert!(emotion_groups_valid(&groups, &deck));
        let unique: std::collections::HashSet<_> = groups.iter().flatten().cloned().collect();
        assert_eq!(unique.len(), 5);
    }

    #[test]
    fn validity_rejects_missing_unknown_and_duplicate_prompts() {
        let deck = deck(&["a", "b", "c"]);
        assert!(emotion_groups_valid(
            &[vec!["a".into(), "b".into()], vec!["c".into()]],
            &deck
        ));
        assert!(!emotion_groups_valid(
            &[vec!["a".into()], vec!["b".into()]],
            &deck
        ));
        assert!(!emotion_groups_valid(
            &[vec!["a".into(), "b".into(), "c".into(), "d".into()]],
            &deck
        ));
        assert!(!emotion_groups_valid(
            &[vec!["a".into(), "a".into(), "b".into(), "c".into()]],
            &deck
        ));
        assert!(!emotion_groups_valid(&[], &deck));
    }

    #[test]
    fn group_state_roundtrips_and_is_cleared_with_deck_data() {
        let dir = tempfile::tempdir().unwrap();
        let database = dir.path().join("practice.db");
        let mut state = EmotionGroupState {
            mode: EmotionTrainingMode::Grouped,
            group_size: 2,
            groups: vec![vec!["a".to_owned(), "b".to_owned()], vec!["c".to_owned()]],
            current_group: 1,
        };
        crate::history::save_emotion_group_state(&database, "emotion", &state).unwrap();
        let loaded = crate::history::load_emotion_group_state(&database, "emotion")
            .unwrap()
            .unwrap();
        assert_eq!(loaded, state);

        state.current_group = 0;
        crate::history::save_emotion_group_state(&database, "emotion", &state).unwrap();
        assert_eq!(
            crate::history::load_emotion_group_state(&database, "emotion")
                .unwrap()
                .unwrap()
                .current_group,
            0
        );

        crate::history::delete_deck_data(&database, "emotion").unwrap();
        assert!(
            crate::history::load_emotion_group_state(&database, "emotion")
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn reverse_modes_parse_without_stem() {
        for mode in [
            EmotionQuizMode::ReverseSituation,
            EmotionQuizMode::ReverseDefinition,
        ] {
            let question = parse_emotion_question(
                r#"{"correct":"Ari receives unexpected news.","distractors":["Lee reads a menu.","Jo sees a train.","Kai writes a letter."]}"#,
                "melancholic",
                mode,
            )
            .unwrap();
            let expected_stem = match mode {
                EmotionQuizMode::ReverseSituation => {
                    "Which situation best fits the meaning and use of ‘melancholic’?"
                }
                EmotionQuizMode::ReverseDefinition => {
                    "Which definition best matches ‘melancholic’?"
                }
                _ => unreachable!(),
            };
            assert_eq!(question.stem, expected_stem);
            assert_eq!(question.options.len(), 4);
        }
    }

    #[test]
    fn prompt_loads_requirements_and_remark_from_pack_files() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("requirements.json"),
            r#"{"situation":{"mode":"情境练习","instruction":"写情境","remark":"注意规则"}}"#,
        )
        .unwrap();
        let mut deck = deck(&["happy"]);
        deck.asset_root = dir.path().to_path_buf();
        deck.requirements_file = Some("requirements.json".to_owned());
        deck.user_prompt =
            "训练目标：{word}\n题型：{mode}\n要求：{instruction}\n备注：{remark}".to_owned();

        let prompt =
            render_emotion_prompt(&deck, &deck.items[0], EmotionQuizMode::Situation).unwrap();
        assert_eq!(
            prompt,
            "训练目标：happy\n题型：情境练习\n要求：写情境\n备注：注意规则"
        );
    }

    #[test]
    fn prompt_rejects_missing_mode_requirement() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("requirements.json"),
            r#"{"situation":{"mode":"情境练习","instruction":"写情境"}}"#,
        )
        .unwrap();
        let mut deck = deck(&["happy"]);
        deck.asset_root = dir.path().to_path_buf();
        deck.requirements_file = Some("requirements.json".to_owned());
        deck.user_prompt = "要求：{instruction}".to_owned();

        let error =
            render_emotion_prompt(&deck, &deck.items[0], EmotionQuizMode::Definition).unwrap_err();
        assert!(error.to_string().contains("definition"));
    }
}

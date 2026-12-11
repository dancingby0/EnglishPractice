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
}

impl EmotionQuizMode {
    pub const ALL: [Self; 4] = [
        Self::Situation,
        Self::ReverseSituation,
        Self::Definition,
        Self::ReverseDefinition,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Situation => "情境选择",
            Self::ReverseSituation => "情境反选择",
            Self::Definition => "定义选择",
            Self::ReverseDefinition => "定义反选择",
        }
    }

    fn instructions(self) -> &'static str {
        match self {
            Self::Situation => "写一个简短的具体情境，指定一个人物，并问该人物最可能感到什么。四个候选都用单个英语情绪形容词，正确候选原样使用目标词。",
            Self::ReverseSituation => "stem 留空，由程序用目标词生成题干。四个候选各写一个简短且独立的具体情境。只有正确候选中的人物最可能体会到目标情绪。",
            Self::Definition => "用简短英文定义描述目标情绪，并问哪个词最符合该定义。四个候选都用单个英语情绪形容词，正确候选原样使用目标词。",
            Self::ReverseDefinition => "stem 留空，由程序用目标词生成题干。四个候选都用简短英文定义描述不同的情绪，只有正确候选定义目标词。",
        }
    }

    fn fixed_stem(self, word: &str) -> Option<String> {
        match self {
            Self::ReverseSituation => Some(format!(
                "Which situation best illustrates feeling ‘{word}’?"
            )),
            Self::ReverseDefinition => Some(format!("Which definition best matches ‘{word}’?")),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub struct EmotionQuestion {
    pub stem: String,
    pub options: [String; 4],
    pub correct_index: usize,
}

#[derive(Deserialize)]
struct GeneratedQuestion {
    #[serde(default)]
    stem: String,
    correct: String,
    distractors: [String; 3],
}

pub fn generate_emotion_question(
    paths: &RuntimePaths,
    deck: &DeckDefinition,
    target: &DeckItem,
    mode: EmotionQuizMode,
) -> Result<EmotionQuestion> {
    let prompt = render_prompt_single_pass(
        &deck.user_prompt,
        &[
            ("{word}", &target.prompt),
            ("{meaning}", target.llm_reference_answer()),
            ("{mode}", mode.label()),
            ("{instructions}", mode.instructions()),
        ],
    );
    let content = call_chat_completions(paths, &deck.system_prompt, &prompt, None)?;
    parse_emotion_question(&content, &target.prompt, mode)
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
    })
}

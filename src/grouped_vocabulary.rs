//! Adaptive word targeting with four locally graded, semantically checked options.
use anyhow::{ensure, Context, Result};
use rand::seq::SliceRandom;
use serde::Deserialize;

use crate::ai_judge::{
    call_chat_completions, render_prompt_single_pass, strip_markdown_json_fence,
};
use crate::config::RuntimePaths;
use crate::decks::{DeckDefinition, DeckItem};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GroupedQuizMode {
    #[default]
    Sentence,
    Situation,
    Definition,
}

impl GroupedQuizMode {
    pub const ALL: [Self; 3] = [Self::Sentence, Self::Situation, Self::Definition];
    pub fn label(self) -> &'static str {
        match self {
            Self::Sentence => "句子填空",
            Self::Situation => "情境练习",
            Self::Definition => "定义练习",
        }
    }
    fn instructions(self) -> &'static str {
        match self {
            Self::Sentence => "写一个自然英文句子，恰好用一个 ____ 替代目标词，填入规定的单数或原形。给出充分线索使另外三个词必定错误。",
            Self::Situation => "写一个具体英文情境，询问对应名称。情境必须包含决定性特征，保证另外三个词必定错误。",
            Self::Definition => "写一个准确英文定义，询问对应词语。定义必须足以排除另外三个词。",
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GeneratedQuestion {
    word: String,
    stem: String,
    explanation: String,
    distractors: [Distractor; 3],
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Distractor {
    word: String,
    reason: String,
}

#[derive(Debug)]
pub struct GroupedQuestion {
    pub word: String,
    pub stem: String,
    pub explanation: String,
    pub options: [String; 4],
}

#[derive(Debug)]
pub struct GroupedRound {
    pub category: String,
    pub mode: GroupedQuizMode,
    pub question: GroupedQuestion,
}

/// Explicit semantic overlaps are symmetric even if only one entry declares them.
pub fn can_contrast(target: &DeckItem, other: &DeckItem) -> bool {
    target.prompt != other.prompt
        && !target.ambiguous_with.contains(&other.prompt)
        && !other.ambiguous_with.contains(&target.prompt)
        && std::iter::once(&other.canonical_name)
            .chain(&other.aliases)
            .all(|answer| target.matches_answer(answer).is_none())
        && std::iter::once(&target.canonical_name)
            .chain(&target.aliases)
            .all(|answer| other.matches_answer(answer).is_none())
}

/// Related candidates are shuffled; small groups may borrow other deck words.
pub fn candidate_pool(deck: &DeckDefinition, target: &DeckItem) -> Result<Vec<DeckItem>> {
    let mut related = deck
        .items
        .iter()
        .filter(|item| item.category == target.category && can_contrast(target, item))
        .cloned()
        .collect::<Vec<_>>();
    related.shuffle(&mut rand::thread_rng());
    if related.len() < 3 {
        let mut fallback = deck
            .items
            .iter()
            .filter(|item| item.category != target.category && can_contrast(target, item))
            .cloned()
            .collect::<Vec<_>>();
        fallback.shuffle(&mut rand::thread_rng());
        related.extend(fallback.into_iter().take(3 - related.len()));
    }
    ensure!(related.len() >= 3, "目标词缺少三个可用的错误选项");
    // Leave the model room to exclude context-dependent ambiguities.
    related.truncate(16);
    Ok(related)
}

pub fn parse_grouped_question(
    content: &str,
    target: &DeckItem,
    candidates: &[DeckItem],
    mode: GroupedQuizMode,
) -> Result<GroupedRound> {
    let generated: GeneratedQuestion = serde_json::from_str(strip_markdown_json_fence(content))
        .context("模型没有返回四选项题目 JSON")?;
    ensure!(
        generated.word == target.prompt,
        "模型更换了调度器指定的目标词"
    );
    ensure!(
        !generated.stem.trim().is_empty() && !generated.explanation.trim().is_empty(),
        "题干和解析不能为空"
    );
    if mode == GroupedQuizMode::Sentence {
        ensure!(
            generated.stem.matches("____").count() == 1,
            "填空题必须恰好包含一个 ____"
        );
    }
    for answer in std::iter::once(&target.canonical_name).chain(&target.aliases) {
        let pattern = format!(r"(?i)\b{}\b", regex::escape(answer));
        ensure!(
            !regex::Regex::new(&pattern)?.is_match(&generated.stem),
            "题干泄露了目标词"
        );
    }
    let mut options = vec![target.prompt.clone()];
    let mut explanation = generated.explanation;
    for wrong in generated.distractors {
        let item = candidates
            .iter()
            .find(|item| item.prompt == wrong.word)
            .context("模型选取了候选池之外的词")?;
        ensure!(can_contrast(target, item), "选项与目标词同义或可能同时正确");
        ensure!(!options.contains(&wrong.word), "选项重复");
        ensure!(
            !wrong.reason.trim().is_empty(),
            "每个错误选项必须解释为什么必定错误"
        );
        explanation.push_str(&format!("\n{}：{}", item.canonical_name, wrong.reason));
        options.push(wrong.word);
    }
    options.shuffle(&mut rand::thread_rng());
    Ok(GroupedRound {
        category: target.category.clone(),
        mode,
        question: GroupedQuestion {
            word: target.prompt.clone(),
            stem: generated.stem,
            explanation,
            options: options
                .try_into()
                .expect("one target and three distractors"),
        },
    })
}

fn word_spec(item: &DeckItem) -> serde_json::Value {
    serde_json::json!({"id":item.prompt,"word":item.canonical_name,"aliases":item.aliases,"meaning":item.hint})
}

pub fn validate_semantic_review(content: &str, question: &GroupedQuestion) -> Result<()> {
    #[derive(Deserialize)]
    struct Review {
        answers: [Answer; 4],
    }
    #[derive(Deserialize)]
    struct Answer {
        word: String,
        fits: bool,
        reason: String,
    }
    let review: Review =
        serde_json::from_str(strip_markdown_json_fence(content)).context("题目审查 JSON 无效")?;
    let mut seen = std::collections::HashSet::new();
    for answer in review.answers {
        ensure!(
            question.options.contains(&answer.word) && seen.insert(answer.word.clone()),
            "审查必须覆盖四个不同的选项"
        );
        ensure!(!answer.reason.trim().is_empty(), "审查缺少判定依据");
        ensure!(
            answer.fits == (answer.word == question.word),
            "题目存在歧义或目标词不成立：{}",
            answer.reason
        );
    }
    Ok(())
}

pub fn generate_grouped_round(
    paths: &RuntimePaths,
    deck: &DeckDefinition,
    target: &DeckItem,
    mode: GroupedQuizMode,
) -> Result<GroupedRound> {
    let candidates = candidate_pool(deck, target)?;
    let words = serde_json::to_string(&candidates.iter().map(word_spec).collect::<Vec<_>>())?;
    let target_spec = word_spec(target).to_string();
    let instructions = format!("{}\n必须保留指定目标词作为唯一正确选项，从候选池中选三个错误选项，不能用同义词或可能同时成立的词凑数。通称、子类、交叉结构或用途均需按本题语境判断；必要时改写题干。返回 {{\"word\":\"目标id\",\"stem\":\"英文题干\",\"explanation\":\"中文解析\",\"distractors\":[{{\"word\":\"候选id\",\"reason\":\"必定错误的理由\"}}, ...]}}，distractors 恰好三项。", mode.instructions());
    let prompt = render_prompt_single_pass(
        &deck.user_prompt,
        &[
            ("{category}", &target.category),
            ("{words}", &words),
            ("{target}", &target_spec),
            ("{mode}", mode.label()),
            ("{instructions}", &instructions),
        ],
    );
    // Always enforce the protocol even when importing a pack with older prompts.
    let prompt = format!("{prompt}\n指定目标：{target_spec}\n候选池：{words}\n{instructions}");
    let content = call_chat_completions(paths, &deck.system_prompt, &prompt, None)?;
    let round = parse_grouped_question(&content, target, &candidates, mode)?;
    let specs = deck
        .items
        .iter()
        .filter(|item| round.question.options.contains(&item.prompt))
        .map(word_spec)
        .collect::<Vec<_>>();
    let review_prompt =
        serde_json::json!({"mode":mode.label(),"stem":round.question.stem,"options":specs})
            .to_string();
    let review = call_chat_completions(paths,
        "Independently audit an English vocabulary question. Do not assume a preferred answer. Evaluate EACH option in the supplied context. A synonym, broader category, or overlapping subtype that reasonably fits counts as fits=true, even if another word is more specific. Reject ambiguity rather than rank plausible answers. Check semantic and grammatical fit; in sentence mode fill the blank with that exact word. Return only JSON: {\"answers\":[{\"word\":\"id\",\"fits\":true,\"reason\":\"why it fits or is definitely wrong\"}]}, exactly one entry for each of the four options.",
        &review_prompt, Some(0.0))?;
    validate_semantic_review(&review, &round.question)?;
    Ok(round)
}

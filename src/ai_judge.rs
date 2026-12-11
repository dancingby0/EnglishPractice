//! Regex-first answer matcher with OpenAI-compatible Chat Completions fallback
//! using deck-owned SoT (Skeleton-of-Thought) prompt rendering and parsing.

use std::collections::HashMap;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::{load_config, RuntimePaths, DEFAULT_API_KEY_PLACEHOLDER};
use crate::decks::{load_catalog, DeckDefinition, DeckItem, DeckMode, DEFAULT_DECK_ID};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JudgeSource {
    /// Answer matched one of the item's `reference_answers` regexes locally without calling LLM.
    RegexMatch {
        matched_pattern: String,
    },
    /// Answer did not match local regexes and was judged by the configured LLM.
    AiModel,
    RegexMiss,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JudgeOutcome {
    pub correct: bool,
    pub reply: String,
    pub source: JudgeSource,
}

impl JudgeOutcome {
    pub fn regex_hit(matched_pattern: &str) -> Self {
        Self {
            correct: true,
            reply: format!("直接匹配参考答案正则：{matched_pattern}"),
            source: JudgeSource::RegexMatch {
                matched_pattern: matched_pattern.to_string(),
            },
        }
    }

    pub fn is_regex_match(&self) -> bool {
        matches!(self.source, JudgeSource::RegexMatch { .. })
    }

    pub fn verdict_label(&self) -> &'static str {
        if self.correct {
            "正确"
        } else {
            "错误"
        }
    }
}

/// Performs single-pass left-to-right token substitution so literal braces in `{symbol}`,
/// `{reference_answers}`, or `{answer}` never collide with other template placeholders.
pub fn render_prompt_single_pass(template: &str, vars: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(template.len() + 64);
    let mut rest = template;

    while let Some(brace_idx) = rest.find('{') {
        out.push_str(&rest[..brace_idx]);
        let candidate = &rest[brace_idx..];

        if let Some(&(token, replacement)) =
            vars.iter().find(|&&(tok, _)| candidate.starts_with(tok))
        {
            out.push_str(replacement);
            rest = &candidate[token.len()..];
        } else {
            out.push('{');
            rest = &candidate[1..];
        }
    }
    out.push_str(rest);
    out
}

pub fn render_user_prompt(
    user_prompt_template: &str,
    symbol: &str,
    reference_answers: &str,
    answer: &str,
) -> String {
    render_prompt_single_pass(
        user_prompt_template,
        &[
            ("{symbol}", symbol),
            ("{prompt}", symbol),
            ("{reference_answers}", reference_answers),
            ("{canonical_name}", reference_answers),
            ("{answer}", answer),
        ],
    )
}

pub fn strip_markdown_json_fence(raw: &str) -> &str {
    let trimmed = raw.trim();
    let fence = "```";
    let Some(after_open) = trimmed.strip_prefix(fence) else {
        return trimmed;
    };

    let body = if let Some(nl_pos) = after_open.find('\n') {
        let lang_tag = after_open[..nl_pos].trim();
        if lang_tag
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            &after_open[nl_pos + 1..]
        } else {
            after_open
        }
    } else {
        after_open
    };

    body.trim()
        .strip_suffix(fence)
        .map(str::trim)
        .unwrap_or_else(|| body.trim())
}

fn parse_verdict_token(raw_verdict: &str) -> Result<bool> {
    let cleaned = raw_verdict
        .trim()
        .trim_matches(|c: char| {
            matches!(
                c,
                '*' | '`'
                    | '"'
                    | '\''
                    | '“'
                    | '”'
                    | '‘'
                    | '’'
                    | '<'
                    | '>'
                    | '['
                    | ']'
                    | '【'
                    | '】'
                    | '。'
                    | '.'
                    | '！'
                    | '!'
                    | '，'
                    | ','
            )
        })
        .trim();

    if cleaned.eq_ignore_ascii_case("true")
        || cleaned.eq_ignore_ascii_case("correct")
        || matches!(cleaned, "正确" | "对" | "匹配")
    {
        Ok(true)
    } else if cleaned.eq_ignore_ascii_case("false")
        || cleaned.eq_ignore_ascii_case("incorrect")
        || cleaned.eq_ignore_ascii_case("wrong")
        || matches!(cleaned, "错误" | "错" | "不匹配" | "不正确")
    {
        Ok(false)
    } else {
        bail!("无法识别的模型判决值：{raw_verdict}");
    }
}

fn strip_bullet_and_emphasis(line: &str) -> &str {
    let mut s = line.trim();
    for prefix in ["- ", "* ", "• ", "1. ", "2. ", "1、", "2、"] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim();
            break;
        }
    }
    s
}

fn split_skeleton_key_value(line: &str) -> Option<(&str, &str)> {
    let s = strip_bullet_and_emphasis(line);
    let colon_pos = s.find(['：', ':'])?;
    let colon_ch = s[colon_pos..].chars().next()?;
    let key = s[..colon_pos]
        .trim()
        .trim_matches(|c: char| matches!(c, '*' | '[' | ']' | '【' | '】'))
        .trim();
    let val = s[colon_pos + colon_ch.len_utf8()..].trim();
    Some((key, val))
}

fn default_reply_for(correct: bool) -> &'static str {
    if correct {
        "回答正确。"
    } else {
        "回答与参考答案不符。"
    }
}

fn parse_json_judge_content(cleaned: &str) -> Result<JudgeOutcome> {
    let val: Value = serde_json::from_str(cleaned).with_context(|| {
        let preview: String = cleaned.chars().take(200).collect();
        format!("模型输出不是合法的 JSON：{preview}")
    })?;

    let Some(obj) = val.as_object() else {
        bail!("模型 JSON 根节点必须是对象");
    };

    let correct = if let Some(c_val) = obj.get("correct") {
        match c_val {
            Value::Bool(b) => *b,
            other => bail!("模型 JSON 的 correct 字段必须是布尔值，实际为：{other}"),
        }
    } else if let Some(v_str) = obj
        .get("verdict")
        .or_else(|| obj.get("判决"))
        .and_then(Value::as_str)
    {
        parse_verdict_token(v_str)?
    } else {
        bail!("模型 JSON 缺少 correct 或 判决 字段");
    };

    let mut reply = String::new();
    for key in ["reply", "回复", "reason", "理由", "feedback"] {
        if let Some(val) = obj.get(key) {
            match val {
                Value::String(s) if !s.trim().is_empty() => {
                    reply = s.trim().to_string();
                    break;
                }
                Value::Null | Value::String(_) => {}
                other => {
                    reply = other.to_string();
                    break;
                }
            }
        }
    }

    if reply.is_empty() {
        reply = default_reply_for(correct).to_string();
    }

    Ok(JudgeOutcome {
        correct,
        reply,
        source: JudgeSource::AiModel,
    })
}

/// Parses either a 2-line SoT skeleton (`判决：正确/错误` + `回复：...`) or a JSON object fallback.
pub fn parse_judge_content(raw_content: &str) -> Result<JudgeOutcome> {
    let cleaned = strip_markdown_json_fence(raw_content);
    if cleaned.starts_with('{') {
        return parse_json_judge_content(cleaned);
    }

    let mut verdict: Option<bool> = None;
    let mut reply_lines: Vec<String> = Vec::new();
    let mut in_reply = false;

    for raw_line in cleaned.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }

        if let Some((key, val)) = split_skeleton_key_value(trimmed) {
            if key.eq_ignore_ascii_case("verdict")
                || matches!(key, "判决" | "判定" | "结论" | "结果")
            {
                verdict = Some(parse_verdict_token(val)?);
                in_reply = false;
                continue;
            }
            if key.eq_ignore_ascii_case("reply")
                || key.eq_ignore_ascii_case("reason")
                || key.eq_ignore_ascii_case("feedback")
                || matches!(key, "回复" | "理由" | "原因" | "说明")
            {
                if !val.is_empty() {
                    reply_lines.push(val.to_string());
                }
                in_reply = true;
                continue;
            }
        }

        if in_reply {
            reply_lines.push(trimmed.to_string());
        }
    }

    let Some(correct) = verdict else {
        let preview: String = raw_content.chars().take(200).collect();
        bail!("模型输出未遵循 SoT 骨架（缺少“判决：正确/错误”）：{preview}");
    };

    let joined_reply = reply_lines.join(" ").trim().to_string();
    let reply = if joined_reply.is_empty() {
        default_reply_for(correct).to_string()
    } else {
        joined_reply
    };

    Ok(JudgeOutcome {
        correct,
        reply,
        source: JudgeSource::AiModel,
    })
}

pub fn build_completions_url(base_url: &str) -> String {
    let base = base_url.trim().trim_end_matches('/');
    if base.to_ascii_lowercase().ends_with("/chat/completions") {
        base.to_owned()
    } else {
        format!("{base}/chat/completions")
    }
}

#[derive(Debug, Serialize)]
struct ChatCompletionRequest<'a> {
    model: &'a str,
    temperature: f64,
    messages: [ChatMessage<'a>; 2],
}

#[derive(Debug, Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    #[serde(default)]
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
}

#[derive(Debug, Deserialize)]
struct ChatChoiceMessage {
    content: Option<String>,
}

pub(crate) fn call_chat_completions(
    paths: &RuntimePaths,
    system_prompt: &str,
    user_prompt: &str,
    temperature_override: Option<f64>,
) -> Result<String> {
    let config = load_config(&paths.config_path)?;
    let api_key = config.effective_api_key();
    if api_key.is_empty() || api_key == DEFAULT_API_KEY_PLACEHOLDER {
        bail!(
            "尚未配置有效的 API Key，请在 {} 中填写 api_key 或设置环境变量 ENGLISHPRACTICE_API_KEY。",
            paths.config_path.display()
        );
    }

    let sys_trimmed = system_prompt.trim();
    let usr_trimmed = user_prompt.trim();
    if sys_trimmed.is_empty() || usr_trimmed.is_empty() {
        bail!("当前词组缺少有效的 SystemPrompt 或 UserPrompt。");
    }

    let url = build_completions_url(&config.base_url);
    let payload = ChatCompletionRequest {
        model: &config.model,
        temperature: temperature_override.unwrap_or(config.temperature),
        messages: [
            ChatMessage {
                role: "system",
                content: sys_trimmed,
            },
            ChatMessage {
                role: "user",
                content: usr_trimmed,
            },
        ],
    };

    static HTTP_AGENT: std::sync::OnceLock<ureq::Agent> = std::sync::OnceLock::new();
    let response = match HTTP_AGENT
        .get_or_init(ureq::Agent::new)
        .post(&url)
        .timeout(config.timeout_duration())
        .set("Authorization", &format!("Bearer {api_key}"))
        .set("Content-Type", "application/json")
        .send_json(&payload)
    {
        Ok(resp) => resp,
        Err(ureq::Error::Status(code, resp)) => {
            let body = resp.into_string().unwrap_or_default();
            let preview: String = body.chars().take(300).collect();
            bail!("AI 接口返回 HTTP {code}：{preview}");
        }
        Err(ureq::Error::Transport(transport)) => {
            bail!("网络请求失败：{transport}");
        }
    };

    let parsed: ChatCompletionResponse =
        response.into_json().context("解析 AI 接口响应 JSON 失败")?;

    parsed
        .choices
        .into_iter()
        .next()
        .and_then(|c| c.message.content)
        .context("AI 接口响应缺少 choices[0].message.content")
}

pub fn judge_answer_with_prompts(
    paths: &RuntimePaths,
    system_prompt: &str,
    user_prompt_template: &str,
    symbol: &str,
    answer: &str,
    reference_answers: &str,
) -> Result<JudgeOutcome> {
    let usr_trimmed = user_prompt_template.trim();
    if usr_trimmed.is_empty() {
        bail!("当前词组缺少有效的 SystemPrompt 或 UserPrompt。");
    }
    let user_prompt = render_user_prompt(usr_trimmed, symbol, reference_answers, answer);
    let content = call_chat_completions(paths, system_prompt, &user_prompt, None)?;
    parse_judge_content(&content)
}

pub(crate) fn judge_locally(
    mode: crate::config::JudgeMode,
    deck_mode: DeckMode,
    item: &DeckItem,
    answer: &str,
) -> Option<JudgeOutcome> {
    use crate::config::JudgeMode;
    let local_only = deck_mode == DeckMode::ImageVocabulary || mode == JudgeMode::Local;
    if !local_only && mode == JudgeMode::Llm {
        return None;
    }
    if let Some(matched) = item.matches_answer(answer) {
        return Some(JudgeOutcome::regex_hit(matched));
    }
    local_only.then(|| JudgeOutcome {
        correct: false,
        reply: String::new(),
        source: JudgeSource::RegexMiss,
    })
}

/// Judges using the deck's local rules and the configured fallback policy.
pub fn judge_deck_item_answer(
    paths: &RuntimePaths,
    deck: &DeckDefinition,
    item: &DeckItem,
    answer: &str,
) -> Result<JudgeOutcome> {
    let mode = if deck.mode == DeckMode::ImageVocabulary {
        crate::config::JudgeMode::Local
    } else {
        load_config(&paths.config_path)?.judge_mode
    };
    if let Some(outcome) = judge_locally(mode, deck.mode, item, answer) {
        return Ok(outcome);
    }
    judge_answer_with_prompts(
        paths,
        &deck.system_prompt,
        &deck.user_prompt,
        &item.prompt,
        answer,
        item.llm_reference_answer(),
    )
}

pub fn judge_deck_answer(
    paths: &RuntimePaths,
    deck: &DeckDefinition,
    symbol: &str,
    answer: &str,
    canonical_name: &str,
) -> Result<JudgeOutcome> {
    if let Some(item) = deck.item_for(symbol) {
        return judge_deck_item_answer(paths, deck, item, answer);
    }
    if deck.mode == DeckMode::ImageVocabulary {
        bail!("图片词组中没有词条 {symbol}");
    }

    judge_answer_with_prompts(
        paths,
        &deck.system_prompt,
        &deck.user_prompt,
        symbol,
        answer,
        canonical_name,
    )
}

pub fn judge_answer(
    paths: &RuntimePaths,
    symbol: &str,
    answer: &str,
    canonical_name: &str,
) -> Result<JudgeOutcome> {
    let deck = load_catalog(&paths.packs_dir, Some(&paths.resources_dir))
        .decks
        .into_iter()
        .find(|deck| deck.id == DEFAULT_DECK_ID)
        .context("未安装标点词组")?;
    judge_deck_answer(paths, &deck, symbol, answer, canonical_name)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolVerdict {
    pub symbol_id: String,
    pub correct: bool,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MathJudgeOutcome {
    pub item_verdicts: Vec<SymbolVerdict>,
    pub all_correct: bool,
    pub reference_reading: String,
    pub reply: String,
}

impl MathJudgeOutcome {
    pub fn correct_count(&self) -> usize {
        self.item_verdicts.iter().filter(|v| v.correct).count()
    }
}

fn extract_outer_json_object(raw: &str) -> &str {
    let cleaned = strip_markdown_json_fence(raw);
    if let (Some(start), Some(end)) = (cleaned.find('{'), cleaned.rfind('}')) {
        if start < end {
            return &cleaned[start..=end];
        }
    }
    cleaned
}

/// Strips outer Markdown fences and math delimiters (`$$...$$`, `\[...\]`, `\(...\)`, `$...$`)
/// from a generated LaTeX expression.
pub fn sanitize_generated_latex(raw: &str) -> Result<String> {
    let mut s = strip_markdown_json_fence(raw).trim().to_string();
    loop {
        let before = s.clone();
        let t = s.trim();
        if let Some(inner) = t.strip_prefix("$$").and_then(|r| r.strip_suffix("$$")) {
            s = inner.trim().to_string();
        } else if let Some(inner) = t.strip_prefix(r"\[").and_then(|r| r.strip_suffix(r"\]")) {
            s = inner.trim().to_string();
        } else if let Some(inner) = t.strip_prefix(r"\(").and_then(|r| r.strip_suffix(r"\)")) {
            s = inner.trim().to_string();
        } else if t.len() >= 2
            && t.starts_with('$')
            && t.ends_with('$')
            && !t[1..t.len() - 1].contains('$')
        {
            s = t[1..t.len() - 1].trim().to_string();
        }
        if s == before {
            break;
        }
    }
    let normalized = s
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if normalized.is_empty() {
        bail!("模型生成的数学表达式为空");
    }
    Ok(normalized)
}

/// Parses Stage 1 output (`{"latex": "..."}` or raw/keyed LaTeX fallback) into clean LaTeX.
pub fn parse_generated_math_latex(raw_content: &str) -> Result<String> {
    let json_slice = extract_outer_json_object(raw_content);
    if json_slice.starts_with('{') {
        if let Ok(val) = serde_json::from_str::<Value>(json_slice) {
            if let Some(obj) = val.as_object() {
                for key in ["latex", "expression", "formula", "表达式", "公式"] {
                    if let Some(s) = obj.get(key).and_then(Value::as_str) {
                        return sanitize_generated_latex(s);
                    }
                }
            }
        }
    }
    let cleaned = strip_markdown_json_fence(raw_content);
    for line in cleaned.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some((key, val)) = split_skeleton_key_value(trimmed) {
            if key.eq_ignore_ascii_case("latex")
                || key.eq_ignore_ascii_case("expression")
                || matches!(key, "表达式" | "公式" | "题目")
            {
                return sanitize_generated_latex(val);
            }
        }
    }
    sanitize_generated_latex(cleaned)
}

pub fn format_target_symbols_for_generator(targets: &[DeckItem]) -> String {
    targets
        .iter()
        .enumerate()
        .map(|(idx, item)| {
            let latex_part = if item.latex.is_empty() {
                item.prompt.as_str()
            } else {
                item.latex.as_str()
            };
            format!(
                "{}. id=`{}` | 名称：{} | LaTeX示例：`{}`",
                idx + 1,
                item.prompt,
                item.display_title(),
                latex_part
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn format_target_symbols_for_judge(targets: &[DeckItem]) -> String {
    targets
        .iter()
        .map(|item| {
            let latex_part = if item.latex.is_empty() {
                item.prompt.as_str()
            } else {
                item.latex.as_str()
            };
            format!(
                "- id: `{}` | 含义：{} | 记号：`{}` | 常见英文参考读法：{}",
                item.prompt,
                item.display_title(),
                latex_part,
                item.llm_reference_answer()
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Stage 1 LLM call: generates a valid LaTeX math expression containing all `targets`.
pub fn generate_math_expression(
    paths: &RuntimePaths,
    deck: &DeckDefinition,
    targets: &[DeckItem],
) -> Result<String> {
    if targets.is_empty() {
        bail!("无法生成数学表达式：未提供任何目标符号。");
    }
    let block = format_target_symbols_for_generator(targets);
    let user_prompt = render_prompt_single_pass(
        &deck.generator_user_prompt,
        &[("{target_symbols_block}", &block)],
    );
    let cfg = load_config(&paths.config_path)?;
    let gen_temp = cfg.temperature.max(0.45);
    let raw = call_chat_completions(
        paths,
        &deck.generator_system_prompt,
        &user_prompt,
        Some(gen_temp),
    )?;
    parse_generated_math_latex(&raw)
}

fn parse_verdict_value(val: &Value) -> Result<bool> {
    match val {
        Value::Bool(b) => Ok(*b),
        Value::String(s) => parse_verdict_token(s),
        other => bail!("模型 items[].correct 必须是布尔值，实际为：{other}"),
    }
}

/// Parses Stage 2 per-symbol grading JSON, strictly aligning to `expected_ids`:
/// - Extra/helper symbol IDs hallucinated by the LLM are silently ignored (never scored or recorded).
/// - Missing target IDs fail cleanly instead of polluting forgetting-curve history.
pub fn parse_math_judge_content(
    raw_content: &str,
    expected_ids: &[String],
) -> Result<MathJudgeOutcome> {
    if expected_ids.is_empty() {
        bail!("目标符号列表为空，无法解析判题结果");
    }
    let json_slice = extract_outer_json_object(raw_content);
    let val: Value = serde_json::from_str(json_slice).with_context(|| {
        let preview: String = raw_content.chars().take(240).collect();
        format!("模型逐符号判题输出不是合法的 JSON：{preview}")
    })?;
    let Some(obj) = val.as_object() else {
        bail!("模型逐符号判题 JSON 根节点必须是对象");
    };
    let Some(items_arr) = obj
        .get("items")
        .or_else(|| obj.get("symbols"))
        .or_else(|| obj.get("results"))
        .and_then(Value::as_array)
    else {
        bail!("模型判题 JSON 缺少 items 数组");
    };

    let mut by_lower_id: HashMap<String, (bool, String)> = HashMap::new();
    for entry in items_arr {
        let Some(e_obj) = entry.as_object() else {
            continue;
        };
        let Some(raw_id) = e_obj
            .get("id")
            .or_else(|| e_obj.get("symbol"))
            .or_else(|| e_obj.get("prompt"))
            .and_then(Value::as_str)
        else {
            continue;
        };
        let norm_id = raw_id.trim().trim_matches('`').trim().to_lowercase();
        if norm_id.is_empty() {
            continue;
        }
        let Some(c_val) = e_obj
            .get("correct")
            .or_else(|| e_obj.get("verdict"))
            .or_else(|| e_obj.get("判决"))
        else {
            continue;
        };
        let is_ok = parse_verdict_value(c_val)?;
        let note = e_obj
            .get("note")
            .or_else(|| e_obj.get("reason"))
            .or_else(|| e_obj.get("feedback"))
            .or_else(|| e_obj.get("说明"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        by_lower_id.insert(norm_id, (is_ok, note));
    }

    let mut item_verdicts = Vec::with_capacity(expected_ids.len());
    for exp_id in expected_ids {
        let key = exp_id.trim().to_lowercase();
        let Some((correct, note)) = by_lower_id.get(&key) else {
            bail!("模型判题结果漏掉了目标符号 `{exp_id}`，为保护权重记录未写入本题，请重新提交");
        };
        item_verdicts.push(SymbolVerdict {
            symbol_id: exp_id.clone(),
            correct: *correct,
            note: note.clone(),
        });
    }

    let all_correct = item_verdicts.iter().all(|v| v.correct);
    let reference_reading = obj
        .get("reference_reading")
        .or_else(|| obj.get("reference"))
        .or_else(|| obj.get("参考读法"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let mut reply = obj
        .get("reply")
        .or_else(|| obj.get("feedback"))
        .or_else(|| obj.get("回复"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if reply.is_empty() {
        reply = if all_correct {
            "所有目标数学符号的英文表达均正确。".to_string()
        } else {
            "部分目标数学符号未准确表达，请参考逐项解析与标准读法。".to_string()
        };
    }

    Ok(MathJudgeOutcome {
        item_verdicts,
        all_correct,
        reference_reading,
        reply,
    })
}

/// Stage 2 LLM call: grades the user's English reading of `latex_expression` per target symbol.
pub fn judge_math_expression(
    paths: &RuntimePaths,
    deck: &DeckDefinition,
    latex_expression: &str,
    targets: &[DeckItem],
    answer: &str,
) -> Result<MathJudgeOutcome> {
    if targets.is_empty() {
        bail!("本题没有目标考核符号，无法提交判题。");
    }
    let spec = format_target_symbols_for_judge(targets);
    let user_prompt = render_prompt_single_pass(
        &deck.user_prompt,
        &[
            ("{latex_expression}", latex_expression),
            ("{target_symbols_spec}", &spec),
            ("{answer}", answer),
        ],
    );
    let expected_ids: Vec<String> = targets.iter().map(|t| t.prompt.clone()).collect();
    let raw = call_chat_completions(paths, &deck.system_prompt, &user_prompt, None)?;
    parse_math_judge_content(&raw, &expected_ids)
}

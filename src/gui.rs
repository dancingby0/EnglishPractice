//! eframe / egui desktop GUI for English punctuation and math expression practice.

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread;

use anyhow::Result;
use eframe::egui::{
    self, Align, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, Key, Layout,
    RichText, Stroke, Vec2,
};

use crate::ai_judge::{
    generate_math_expression, judge_answer_with_prompts, judge_locally, judge_math_expression,
    JudgeOutcome, JudgeSource, MathJudgeOutcome,
};
use crate::config::{initialize_files, load_config, AppConfig, RuntimePaths};
use crate::decks::{load_catalog, DeckDefinition, DeckItem, DeckMode};
use crate::emotion_quiz::{generate_emotion_question, EmotionQuestion, EmotionQuizMode};
use crate::history::{
    compute_deck_mastery_score, get_user_bias_for_deck, load_all_user_biases_for_deck,
    load_deck_personal_stats, load_deck_selection_map, record_attempt_for_deck,
    record_attempts_batch_for_deck, save_deck_selection_set, set_user_bias_for_deck,
};
use crate::latex_render::{render_latex_formula, RenderedLatexFormula};
use crate::scheduler::{
    choose_deck_item_excluding_from_db, choose_deck_item_from_db,
    choose_multiple_deck_items_from_db, compute_deck_item_probability_from_db,
    compute_deck_pool_probabilities_from_db,
};
use rand::Rng;

mod overview;
#[cfg(test)]
mod tests;
use overview::{MasteryOverview, OverviewAction};
const SECONDARY: Color32 = Color32::from_rgb(80, 97, 120);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Page {
    Home,
    Add,
    Browse,
    BrowseDeck(usize),
    Stats,
    Mastery(usize),
    Practice(usize),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FeedbackKind {
    Neutral,
    Pending,
    Correct,
    Incorrect,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LastJudgementView {
    pub correct: bool,
    pub model_reply: String,
    pub canonical_name: String,
    pub reference_answers: Vec<String>,
    pub source: JudgeSource,
}

impl LastJudgementView {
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

#[derive(Debug)]
struct AsyncJudgement {
    request_id: u64,
    result: PracticeResult,
}

#[derive(Debug)]
enum PracticeResult {
    WorkerError,
    Symbol {
        symbol: String,
        canonical_name: String,
        reference_answers: Vec<String>,
        answer: String,
        outcome: Result<JudgeOutcome, String>,
    },
    EmotionQuestion(Result<EmotionQuestion, String>),
    MathQuestion(Result<(String, RenderedLatexFormula), String>),
    MathGrade {
        answer: String,
        outcome: Result<MathJudgeOutcome, String>,
    },
}

#[derive(Debug, Clone)]
struct PendingImportBatch {
    archives: Vec<PathBuf>,
    conflicts: Vec<String>,
}

enum ImportWorkerMessage {
    Inspected(Result<PendingImportBatch, String>),
    Finished(Result<String, String>),
}

pub struct PracticeApp {
    pub paths: RuntimePaths,
    pub config: AppConfig,
    pub current_symbol: Option<String>,
    emotion_mode: EmotionQuizMode,
    emotion_question: Option<EmotionQuestion>,
    emotion_choice: Option<usize>,
    picture: Option<egui::TextureHandle>,
    browse_pictures: HashMap<PathBuf, Option<egui::TextureHandle>>,
    current_math_latex: Option<String>,
    rendered_math: Option<RenderedLatexFormula>,
    math_texture: Option<egui::TextureHandle>,
    current_math_targets: Vec<DeckItem>,
    math_selected: HashMap<String, HashSet<String>>,
    math_bias: HashMap<String, HashMap<String, f64>>,
    math_pool_probabilities: HashMap<String, f64>,
    math_search: String,
    show_math_selector: bool,
    page: Page,
    decks: Vec<DeckDefinition>,
    resource_warnings: Vec<String>,
    import_result: Option<Result<String, String>>,
    import_rx: Option<Receiver<ImportWorkerMessage>>,
    pending_import: Option<PendingImportBatch>,
    stats: Vec<anyhow::Result<crate::history::DeckPersonalStats>>,
    mastery: MasteryOverview,
    mastery_rows: Vec<crate::scheduler::SymbolMasteryRow>,
    mastery_error: Option<String>,
    pub current_probability: Option<f64>,
    pub answer_input: String,
    pub user_bias: f64,
    pub last_judgement: Option<LastJudgementView>,
    pub last_math_judgement: Option<MathJudgeOutcome>,
    pub feedback_text: String,
    pub feedback_kind: FeedbackKind,
    pub is_judging: bool,
    pub current_answered: bool,
    pub scheduler_exhausted: bool,
    request_counter: u64,
    active_request_id: Option<u64>,
    in_flight: HashSet<u64>,
    focus_answer_next_frame: bool,
    tx: Sender<AsyncJudgement>,
    rx: Receiver<AsyncJudgement>,
}

impl PracticeApp {
    pub fn new(paths: RuntimePaths) -> Result<Self> {
        initialize_files(&paths)?;
        let (config, init_cfg_err) = match load_config(&paths.config_path) {
            Ok(c) => (c, None),
            Err(e) => (AppConfig::default(), Some(format!("{e:#}"))),
        };
        let (tx, rx) = mpsc::channel();
        let catalog = load_catalog(&paths.packs_dir, Some(&paths.resources_dir));
        let mut app = Self {
            paths,
            config,
            current_symbol: None,
            emotion_mode: EmotionQuizMode::default(),
            emotion_question: None,
            emotion_choice: None,
            picture: None,
            browse_pictures: HashMap::new(),
            current_math_latex: None,
            rendered_math: None,
            math_texture: None,
            current_math_targets: Vec::new(),
            math_selected: HashMap::new(),
            math_bias: HashMap::new(),
            math_pool_probabilities: HashMap::new(),
            math_search: String::new(),
            show_math_selector: true,
            page: Page::Home,
            decks: catalog.decks,
            resource_warnings: catalog.warnings,
            import_result: None,
            import_rx: None,
            pending_import: None,
            stats: Vec::new(),
            mastery: MasteryOverview::default(),
            mastery_rows: Vec::new(),
            mastery_error: None,
            current_probability: None,
            answer_input: String::new(),
            user_bias: 0.0,
            last_judgement: None,
            last_math_judgement: None,
            feedback_text: String::new(),
            feedback_kind: FeedbackKind::Neutral,
            is_judging: false,
            current_answered: false,
            scheduler_exhausted: false,
            request_counter: 0,
            active_request_id: None,
            in_flight: HashSet::new(),
            focus_answer_next_frame: true,
            tx,
            rx,
        };
        if let Some(err) = init_cfg_err {
            app.feedback_text = err;
            app.feedback_kind = FeedbackKind::Error;
        }
        Ok(app)
    }

    fn start_model_request(
        &mut self,
        pending_message: &str,
        ctx: Option<egui::Context>,
        run: impl FnOnce() -> PracticeResult + Send + 'static,
    ) {
        let limit = self.config.max_concurrent_model_requests;
        if self.in_flight.len() >= limit {
            self.feedback_kind = FeedbackKind::Error;
            self.feedback_text = format!(
                "后台模型请求已满（{}/{limit}），请稍后重试。",
                self.in_flight.len()
            );
            self.focus_answer_next_frame = true;
            return;
        }

        self.request_counter = self.request_counter.wrapping_add(1);
        let request_id = self.request_counter;
        let tx = self.tx.clone();
        match thread::Builder::new().spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run))
                .unwrap_or(PracticeResult::WorkerError);
            let _ = tx.send(AsyncJudgement { request_id, result });
            if let Some(ctx) = ctx {
                ctx.request_repaint();
            }
        }) {
            Ok(_) => {
                self.in_flight.insert(request_id);
                self.active_request_id = Some(request_id);
                self.is_judging = true;
                self.feedback_kind = FeedbackKind::Pending;
                self.feedback_text = pending_message.into();
            }
            Err(err) => {
                self.feedback_kind = FeedbackKind::Error;
                self.feedback_text = format!("无法启动后台模型请求：{err}");
            }
        }
    }

    pub fn page(&self) -> Page {
        self.page
    }

    pub fn decks(&self) -> &[DeckDefinition] {
        &self.decks
    }

    fn export_pack(&mut self, index: usize, destination: PathBuf) {
        let deck = self.decks[index].clone();
        let (tx, rx) = mpsc::channel();
        self.import_result = None;
        self.import_rx = Some(rx);
        std::thread::spawn(move || {
            let result = crate::packs::export_pack(&deck, &destination)
                .map(|_| format!("已导出：{}", destination.display()))
                .map_err(|err| format!("{err:#}"));
            let _ = tx.send(ImportWorkerMessage::Finished(result));
        });
    }

    fn choose_export_destination(&mut self, index: usize) {
        let deck = &self.decks[index];
        let default_dir = self
            .paths
            .resources_dir
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("deck-packs");
        if let Some(path) = rfd::FileDialog::new()
            .set_directory(&default_dir)
            .set_file_name(format!("{}.zip", deck.id))
            .add_filter("词组包", &["zip"])
            .save_file()
        {
            self.export_pack(index, path);
        }
    }

    fn inspect_import_batch(&mut self, archives: Vec<PathBuf>) {
        let paths = self.paths.clone();
        let (tx, rx) = mpsc::channel();
        self.import_result = None;
        self.pending_import = None;
        self.import_rx = Some(rx);
        std::thread::spawn(move || {
            let mut outcomes = Vec::new();
            let installed: HashSet<_> = load_catalog(&paths.packs_dir, Some(&paths.resources_dir))
                .decks
                .into_iter()
                .map(|deck| deck.id)
                .collect();
            let mut conflicts = Vec::new();
            let mut seen = HashSet::new();
            for archive in &archives {
                match crate::packs::pack_deck_id(archive) {
                    Ok(id) => {
                        let duplicate_in_batch = !seen.insert(id.clone());
                        if installed.contains(&id) || duplicate_in_batch {
                            conflicts.push(id.clone());
                        }
                        outcomes.push(Ok(()));
                    }
                    Err(err) => outcomes.push(Err(format!("{}：{err:#}", archive.display()))),
                }
            }
            let invalid: Vec<_> = outcomes.into_iter().filter_map(Result::err).collect();
            let batch = PendingImportBatch {
                archives,
                conflicts,
            };
            let message = if invalid.is_empty() {
                ImportWorkerMessage::Inspected(Ok(batch))
            } else {
                ImportWorkerMessage::Inspected(Err(invalid.join("\n")))
            };
            let _ = tx.send(message);
        });
        self.pending_import = None;
    }

    fn start_pack_import(
        &mut self,
        archives: Vec<PathBuf>,
        policy: crate::packs::ImportConflictPolicy,
    ) {
        let paths = self.paths.clone();
        let (tx, rx) = mpsc::channel();
        self.import_result = None;
        self.import_rx = Some(rx);
        std::thread::spawn(move || {
            let mut lines = Vec::new();
            let mut succeeded = false;
            let mut imported_ids = HashSet::new();
            for archive in archives {
                let id = match crate::packs::pack_deck_id(&archive) {
                    Ok(id) => id,
                    Err(err) => {
                        lines.push(format!("失败 {}：{err:#}", archive.display()));
                        continue;
                    }
                };
                if !imported_ids.insert(id.clone())
                    && policy == crate::packs::ImportConflictPolicy::Skip
                {
                    lines.push(format!("跳过 {}：本批次中已有相同 ID", archive.display()));
                    continue;
                }
                match crate::packs::install_pack_with_policy(
                    &archive,
                    &paths.packs_dir,
                    Some(&paths.resources_dir),
                    policy,
                ) {
                    Ok(deck) => {
                        succeeded = true;
                        lines.push(format!("已导入：{}", deck.name));
                    }
                    Err(err)
                        if policy == crate::packs::ImportConflictPolicy::Skip
                            && err.to_string().contains("已存在同 ID") =>
                    {
                        lines.push(format!("跳过 {}：已安装同 ID 词组", archive.display()));
                    }
                    Err(err) => lines.push(format!("失败 {}：{err:#}", archive.display())),
                }
            }
            let _ = tx.send(ImportWorkerMessage::Finished(if succeeded {
                Ok(lines.join("\n"))
            } else {
                Err(lines.join("\n"))
            }));
        });
    }

    fn poll_pack_import(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.import_rx else {
            return;
        };
        let message = match rx.try_recv() {
            Ok(message) => message,
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(std::time::Duration::from_millis(100));
                return;
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                ImportWorkerMessage::Finished(Err("导入线程意外退出".into()))
            }
        };
        self.import_rx = None;
        match message {
            ImportWorkerMessage::Inspected(Ok(batch)) if batch.conflicts.is_empty() => {
                self.start_pack_import(batch.archives, crate::packs::ImportConflictPolicy::Skip);
            }
            ImportWorkerMessage::Inspected(Ok(batch)) => self.pending_import = Some(batch),
            ImportWorkerMessage::Inspected(Err(error)) => self.import_result = Some(Err(error)),
            ImportWorkerMessage::Finished(result) => {
                if result
                    .as_ref()
                    .is_ok_and(|report| report.contains("已导入："))
                {
                    self.navigate(Page::Home);
                    let catalog =
                        load_catalog(&self.paths.packs_dir, Some(&self.paths.resources_dir));
                    self.decks = catalog.decks;
                    self.resource_warnings = catalog.warnings;
                }
                self.import_result = Some(result);
            }
        }
    }

    fn render_import_conflicts(&mut self, ctx: &egui::Context) {
        let Some(batch) = self.pending_import.clone() else {
            return;
        };
        let mut action = None;
        egui::Window::new("发现重复词组 ID")
            .collapsible(false)
            .resizable(true)
            .show(ctx, |ui| {
                ui.label("同 ID 词组将影响本地安装内容。选择本批次冲突处理方式：");
                egui::ScrollArea::vertical().max_height(140.0).show(ui, |ui| {
                    for id in &batch.conflicts { ui.label(format!("• {id}")); }
                });
                ui.label("跳过：本机同 ID 全跳过；本批次重复 ID 保留首个 ZIP。覆盖：ZIP 替换词组文件。增量：按 prompt 合并，ZIP 同名条目优先。训练记录均保留。");
                ui.horizontal(|ui| {
                    if ui.button("全部跳过重复项").clicked() {
                        action = Some(Some(crate::packs::ImportConflictPolicy::Skip));
                    }
                    if ui.button("覆盖重复项").clicked() {
                        action = Some(Some(crate::packs::ImportConflictPolicy::Overwrite));
                    }
                    if ui.button("增量合并重复项").clicked() {
                        action = Some(Some(crate::packs::ImportConflictPolicy::Incremental));
                    }
                    if ui.button("取消").clicked() { action = Some(None); }
                });
            });
        if let Some(action) = action {
            self.pending_import = None;
            if let Some(policy) = action {
                self.start_pack_import(batch.archives, policy);
            }
        }
    }

    fn render_pack_import(&mut self, ui: &mut egui::Ui) {
        if ui
            .add_enabled(
                self.import_rx.is_none() && self.pending_import.is_none(),
                egui::Button::new("选择 ZIP（可多选）…"),
            )
            .clicked()
        {
            if let Some(paths) = rfd::FileDialog::new()
                .add_filter("词组包", &["zip"])
                .pick_files()
            {
                self.inspect_import_batch(paths);
                ui.ctx().request_repaint();
            }
        }
        if self.import_rx.is_some() {
            ui.label(muted("正在检查或导入词组包…"));
        }
        match &self.import_result {
            Some(Ok(report)) => {
                ui.label(report);
            }
            Some(Err(err)) => {
                ui.colored_label(Color32::DARK_RED, err);
            }
            None => {}
        }
    }

    pub fn navigate(&mut self, page: Page) {
        if matches!(page, Page::Practice(index) | Page::BrowseDeck(index) | Page::Mastery(index) if index >= self.decks.len())
        {
            return;
        }
        self.page = page;
        self.active_request_id = None;
        self.is_judging = false;
        self.current_answered = false;
        self.scheduler_exhausted = false;
        self.current_symbol = None;
        self.picture = None;
        self.browse_pictures.clear();
        self.current_probability = None;
        self.answer_input.clear();
        self.last_judgement = None;
        self.last_math_judgement = None;
        self.clear_math_question();
        self.emotion_question = None;
        self.emotion_choice = None;
        self.feedback_text.clear();
        self.feedback_kind = FeedbackKind::Neutral;
        match page {
            Page::Practice(index) if self.decks[index].is_math_expression() => {
                self.load_math_selection(index);
            }
            Page::Practice(index)
                if matches!(
                    self.decks[index].mode,
                    DeckMode::SingleSymbol | DeckMode::ImageVocabulary
                ) =>
            {
                self.next_question()
            }
            Page::Mastery(index) => {
                self.mastery = MasteryOverview::default();
                self.refresh_mastery(index);
            }
            Page::Stats => {
                self.stats = self
                    .decks
                    .iter()
                    .map(|deck| load_deck_personal_stats(&self.paths.database_path, &deck.id))
                    .collect();
            }
            _ => {}
        }
    }

    fn refresh_mastery(&mut self, index: usize) {
        let deck = &self.decks[index];
        match crate::scheduler::build_deck_mastery_overview(
            &self.paths.database_path,
            &deck.id,
            &deck.items,
            &self.config,
        ) {
            Ok(rows) => {
                self.mastery_rows = rows;
                self.mastery_error = None;
            }
            Err(error) => {
                self.mastery_rows.clear();
                self.mastery_error = Some(format!("无法读取掌握度：{error:#}"));
            }
        }
    }

    fn render_mastery(&mut self, ui: &mut egui::Ui, index: usize) {
        if ui.button("返回统计").clicked() {
            self.navigate(Page::Stats);
            return;
        }
        if let Some(error) = &self.mastery_error {
            ui.colored_label(Color32::DARK_RED, error);
        }
        let deck = &self.decks[index];
        let total = self
            .stats
            .get(index)
            .and_then(|stats| stats.as_ref().ok())
            .map(|stats| stats.total_attempts as u64);
        let can_target = matches!(
            deck.mode,
            DeckMode::SingleSymbol | DeckMode::ImageVocabulary
        );
        match self.mastery.show(
            ui,
            &self.config,
            total,
            self.mastery_rows.clone(),
            can_target,
        ) {
            Some(OverviewAction::Bias(symbol, bias)) => {
                let bias = self.config.clamp_user_bias(bias);
                match set_user_bias_for_deck(&self.paths.database_path, &deck.id, &symbol, bias) {
                    Ok(()) => self.refresh_mastery(index),
                    Err(error) => self.mastery_error = Some(format!("保存用户权重失败：{error:#}")),
                }
                ui.ctx().request_repaint();
            }
            Some(OverviewAction::Practice(symbol)) => {
                self.navigate(Page::Practice(index));
                self.user_bias = get_user_bias_for_deck(
                    &self.paths.database_path,
                    &self.decks[index].id,
                    &symbol,
                )
                .map(|bias| self.config.clamp_user_bias(bias))
                .unwrap_or(0.0);
                self.current_probability = self.current_pool_probability(&symbol).ok();
                self.current_symbol = Some(symbol);
                self.scheduler_exhausted = false;
                self.focus_answer_next_frame = true;
                ui.ctx().request_repaint();
            }
            None => {}
        }
    }

    fn active_deck(&self) -> Option<&DeckDefinition> {
        match self.page {
            Page::Practice(index) => self.decks.get(index),
            _ => None,
        }
    }

    fn current_pool_probability(&self, symbol: &str) -> Result<f64> {
        let deck = self
            .active_deck()
            .ok_or_else(|| anyhow::anyhow!("没有正在练习的词组"))?;
        compute_deck_item_probability_from_db(
            &self.paths.database_path,
            &deck.id,
            &deck.items,
            &self.config,
            symbol,
        )
    }

    pub fn next_question(&mut self) {
        let Page::Practice(index) = self.page else {
            return;
        };
        let cfg_err = match load_config(&self.paths.config_path) {
            Ok(fresh_cfg) => {
                self.config = fresh_cfg;
                None
            }
            Err(e) => Some(format!("{e:#}")),
        };
        let exclude = if self.current_answered {
            None
        } else {
            self.current_symbol.clone()
        };
        self.active_request_id = None;
        self.is_judging = false;
        self.current_answered = false;
        self.last_judgement = None;
        self.last_math_judgement = None;
        self.picture = None;

        let deck = &self.decks[index];
        match deck.mode {
            DeckMode::MathExpression => {
                self.next_math_question(index);
                return;
            }
            DeckMode::EmotionQuiz => {
                self.next_emotion_question(index);
                return;
            }
            DeckMode::SingleSymbol | DeckMode::ImageVocabulary => {}
        }
        match choose_deck_item_excluding_from_db(
            &self.paths.database_path,
            &deck.id,
            &deck.items,
            &self.config,
            exclude.as_deref(),
        ) {
            Ok((item, prob)) => {
                let saved_bias =
                    get_user_bias_for_deck(&self.paths.database_path, &deck.id, &item.prompt)
                        .unwrap_or(0.0);
                self.current_symbol = Some(item.prompt);
                self.current_probability = Some(prob);
                self.scheduler_exhausted = false;
                self.answer_input.clear();
                if let Some(err) = cfg_err {
                    self.feedback_text = err;
                    self.feedback_kind = FeedbackKind::Error;
                } else {
                    self.feedback_text.clear();
                    self.feedback_kind = FeedbackKind::Neutral;
                }
                self.user_bias = self.config.clamp_user_bias(saved_bias);
                self.focus_answer_next_frame = true;
            }
            Err(err) => {
                self.current_symbol = None;
                self.current_probability = None;
                self.scheduler_exhausted = true;
                self.feedback_text = format!("{err}\n请检查最近出题排除配置或重启练习。");
                self.feedback_kind = FeedbackKind::Error;
            }
        }
    }

    pub fn submit_current(&mut self, ctx: Option<egui::Context>) {
        if self
            .active_deck()
            .is_some_and(DeckDefinition::is_math_expression)
        {
            self.submit_math(ctx);
            return;
        }
        if self
            .active_deck()
            .is_some_and(|deck| deck.mode == DeckMode::EmotionQuiz)
            || self.is_judging
            || self.current_answered
            || self.scheduler_exhausted
        {
            return;
        }
        let Some(symbol) = self.current_symbol.as_deref() else {
            return;
        };
        let is_picture = self
            .active_deck()
            .is_some_and(|deck| deck.mode == DeckMode::ImageVocabulary);
        let trimmed = self.answer_input.trim().to_string();
        if trimmed.is_empty() {
            self.feedback_text = if is_picture {
                "请输入图片中物品的英文名称。"
            } else {
                "请先输入符号英文名称。"
            }
            .into();
            self.feedback_kind = FeedbackKind::Error;
            self.focus_answer_next_frame = true;
            return;
        }

        let sym_owned = symbol.to_string();
        let Some(deck) = self.active_deck() else {
            return;
        };
        let Some(item) = deck.item_for(&sym_owned) else {
            return;
        };
        let canonical_word = item.llm_reference_answer().to_owned();
        let ref_list = item.reference_answers.clone();
        let judge_config = if is_picture {
            None
        } else {
            match load_config(&self.paths.config_path) {
                Ok(config) => Some(config),
                Err(error) => {
                    self.feedback_kind = FeedbackKind::Error;
                    self.feedback_text = format!("无法加载判题配置：{error:#}");
                    return;
                }
            }
        };
        let mode = judge_config
            .as_ref()
            .map_or(crate::config::JudgeMode::Local, |c| c.judge_mode);
        if let Some(outcome) = judge_locally(mode, deck.mode, item, &trimmed) {
            self.record_completed_judgement(
                &sym_owned,
                &trimmed,
                canonical_word,
                ref_list,
                outcome,
            );
            return;
        }
        let sys_prompt = deck.system_prompt.clone();
        let usr_prompt = deck.user_prompt.clone();
        if let Some(cfg) = judge_config {
            self.config.max_concurrent_model_requests = cfg.max_concurrent_model_requests;
        }

        let paths = self.paths.clone();
        self.start_model_request("正在请求大模型判定…", ctx, move || {
            let outcome = judge_answer_with_prompts(
                &paths,
                &sys_prompt,
                &usr_prompt,
                &sym_owned,
                &trimmed,
                &canonical_word,
            )
            .map_err(|e| format!("{e:#}"));
            PracticeResult::Symbol {
                symbol: sym_owned,
                canonical_name: canonical_word,
                reference_answers: ref_list,
                answer: trimmed,
                outcome,
            }
        });
    }

    fn record_completed_judgement(
        &mut self,
        symbol: &str,
        answer: &str,
        canonical_name: String,
        reference_answers: Vec<String>,
        res: JudgeOutcome,
    ) {
        let Some(deck_id) = self.active_deck().map(|d| d.id.clone()) else {
            return;
        };
        if let Err(db_err) = record_attempt_for_deck(
            &self.paths.database_path,
            &deck_id,
            symbol,
            answer,
            res.correct,
        ) {
            self.feedback_kind = FeedbackKind::Error;
            self.feedback_text = format!("记录练习结果失败：{db_err}");
            self.focus_answer_next_frame = true;
            return;
        }
        self.current_answered = true;
        if let Ok(new_prob) = self.current_pool_probability(symbol) {
            self.current_probability = Some(new_prob);
        }
        let verdict_str = res.verdict_label();
        let feedback_summary = match &res.source {
            JudgeSource::RegexMatch { matched_pattern } => {
                format!("判定：正确（匹配参考答案正则）\n命中正则：{matched_pattern}")
            }
            JudgeSource::RegexMiss => "判定：错误".into(),
            JudgeSource::AiModel => {
                format!("模型判决：{verdict_str}\n模型回复：{}", res.reply)
            }
        };
        let is_correct = res.correct;
        self.last_judgement = Some(LastJudgementView {
            correct: res.correct,
            model_reply: res.reply,
            canonical_name,
            reference_answers,
            source: res.source,
        });
        self.feedback_text = feedback_summary;
        self.feedback_kind = if is_correct {
            FeedbackKind::Correct
        } else {
            FeedbackKind::Incorrect
        };
    }

    pub fn poll_judgements(&mut self) {
        while let Ok(msg) = self.rx.try_recv() {
            self.in_flight.remove(&msg.request_id);
            if self.active_request_id != Some(msg.request_id) {
                continue;
            }
            self.active_request_id = None;
            self.is_judging = false;

            match msg.result {
                PracticeResult::WorkerError => {
                    self.feedback_kind = FeedbackKind::Error;
                    self.feedback_text = "后台模型任务异常退出，请重试。".into();
                    self.focus_answer_next_frame = true;
                }
                PracticeResult::Symbol {
                    symbol,
                    canonical_name,
                    reference_answers,
                    answer,
                    outcome,
                } => match outcome {
                    Ok(result) => self.record_completed_judgement(
                        &symbol,
                        &answer,
                        canonical_name,
                        reference_answers,
                        result,
                    ),
                    Err(error) => {
                        self.feedback_kind = FeedbackKind::Error;
                        self.feedback_text = format!("判定失败，未记录本题：{error}");
                        self.focus_answer_next_frame = true;
                    }
                },
                PracticeResult::EmotionQuestion(Ok(question)) => {
                    self.emotion_question = Some(question);
                    self.feedback_kind = FeedbackKind::Neutral;
                    self.feedback_text.clear();
                }
                PracticeResult::MathQuestion(Ok((latex, rendered))) => {
                    self.current_math_latex = Some(latex);
                    self.rendered_math = Some(rendered);
                    self.feedback_kind = FeedbackKind::Neutral;
                    self.feedback_text.clear();
                }
                PracticeResult::MathGrade {
                    answer,
                    outcome: Ok(outcome),
                } => {
                    self.record_math_grade(&answer, outcome);
                }
                PracticeResult::EmotionQuestion(Err(error))
                | PracticeResult::MathQuestion(Err(error))
                | PracticeResult::MathGrade {
                    outcome: Err(error),
                    ..
                } => {
                    self.feedback_kind = FeedbackKind::Error;
                    self.feedback_text = error;
                }
            }
        }
    }

    pub fn set_emotion_mode(&mut self, mode: EmotionQuizMode) {
        self.emotion_mode = mode;
    }

    pub fn emotion_question(&self) -> Option<&EmotionQuestion> {
        self.emotion_question.as_ref()
    }

    fn next_emotion_question(&mut self, index: usize) {
        self.emotion_question = None;
        self.emotion_choice = None;
        self.current_symbol = None;
        let deck = &self.decks[index];
        let target = match choose_deck_item_from_db(
            &self.paths.database_path,
            &deck.id,
            &deck.items,
            &self.config,
        ) {
            Ok((item, _)) => item,
            Err(error) => {
                self.feedback_kind = FeedbackKind::Error;
                self.feedback_text = format!("抽取情绪词失败：{error:#}");
                return;
            }
        };
        self.current_symbol = Some(target.prompt.clone());
        let paths = self.paths.clone();
        let deck = deck.clone();
        let mode = self.emotion_mode;
        self.start_model_request("正在生成情绪词题目…", None, move || {
            PracticeResult::EmotionQuestion(
                generate_emotion_question(&paths, &deck, &target, mode)
                    .map_err(|error| format!("生成情绪词题目失败：{error:#}")),
            )
        });
    }

    pub fn submit_emotion_choice(&mut self, choice: usize) {
        if self.is_judging || self.current_answered {
            return;
        }
        let (Some(deck), Some(word), Some(question)) = (
            self.active_deck(),
            self.current_symbol.as_deref(),
            self.emotion_question.as_ref(),
        ) else {
            return;
        };
        let Some(answer) = question.options.get(choice) else {
            return;
        };
        let correct = choice == question.correct_index;
        if let Err(error) =
            record_attempt_for_deck(&self.paths.database_path, &deck.id, word, answer, correct)
        {
            self.feedback_kind = FeedbackKind::Error;
            self.feedback_text = format!("保存情绪词练习结果失败：{error:#}");
            return;
        }
        self.emotion_choice = Some(choice);
        self.current_answered = true;
        self.feedback_kind = if correct {
            FeedbackKind::Correct
        } else {
            FeedbackKind::Incorrect
        };
        self.feedback_text.clear();
    }

    fn load_math_selection(&mut self, index: usize) {
        let deck = self.decks[index].clone();
        if self.math_selected.contains_key(&deck.id) {
            return;
        }
        let stored =
            load_deck_selection_map(&self.paths.database_path, &deck.id).unwrap_or_default();
        let selected: HashSet<String> = deck
            .items
            .iter()
            .filter(|item| {
                stored
                    .get(&item.prompt)
                    .copied()
                    .unwrap_or(item.default_selected)
            })
            .map(|item| item.prompt.clone())
            .collect();
        self.math_selected.insert(deck.id.clone(), selected);
        self.math_bias.insert(
            deck.id.clone(),
            load_all_user_biases_for_deck(&self.paths.database_path, &deck.id).unwrap_or_default(),
        );
        self.refresh_math_probabilities(index);
    }

    fn math_selected_items(&self, index: usize) -> Vec<DeckItem> {
        let deck = &self.decks[index];
        deck.items
            .iter()
            .filter(|item| {
                self.math_selected
                    .get(&deck.id)
                    .is_some_and(|set| set.contains(&item.prompt))
            })
            .cloned()
            .collect()
    }

    fn refresh_math_probabilities(&mut self, index: usize) {
        let deck = &self.decks[index];
        let items = self.math_selected_items(index);
        self.math_pool_probabilities = compute_deck_pool_probabilities_from_db(
            &self.paths.database_path,
            &deck.id,
            &items,
            &self.config,
        )
        .unwrap_or_default()
        .into_iter()
        .collect();
    }

    pub fn set_math_symbol_selected(&mut self, index: usize, symbol: &str, selected: bool) {
        self.load_math_selection(index);
        let deck = &self.decks[index];
        if deck.item_for(symbol).is_none() {
            return;
        }
        let mut set = self.math_selected[&deck.id].clone();
        if selected {
            set.insert(symbol.to_owned());
        } else {
            set.remove(symbol);
        }
        self.save_math_selection(index, set);
    }

    pub fn set_math_category_selected(&mut self, index: usize, category: &str, selected: bool) {
        self.load_math_selection(index);
        let deck = &self.decks[index];
        let mut set = self.math_selected[&deck.id].clone();
        for item in deck.items.iter().filter(|item| item.category == category) {
            if selected {
                set.insert(item.prompt.clone());
            } else {
                set.remove(&item.prompt);
            }
        }
        self.save_math_selection(index, set);
    }

    fn save_math_selection(&mut self, index: usize, selected: HashSet<String>) {
        let deck = &self.decks[index];
        match save_deck_selection_set(&self.paths.database_path, &deck.id, &deck.items, &selected) {
            Ok(()) => {
                self.math_selected.insert(deck.id.clone(), selected);
                self.refresh_math_probabilities(index);
                if self.scheduler_exhausted && self.current_math_latex.is_none() {
                    self.scheduler_exhausted = false;
                    self.feedback_text.clear();
                    self.feedback_kind = FeedbackKind::Neutral;
                }
            }
            Err(error) => {
                self.feedback_kind = FeedbackKind::Error;
                self.feedback_text = format!("保存符号勾选状态失败：{error}");
            }
        }
    }

    fn clear_math_question(&mut self) {
        self.current_math_latex = None;
        self.current_math_targets.clear();
        self.rendered_math = None;
        self.math_texture = None;
    }

    fn next_math_question(&mut self, index: usize) {
        self.clear_math_question();
        self.answer_input.clear();
        self.load_math_selection(index);
        let deck = self.decks[index].clone();
        let items = self.math_selected_items(index);
        if items.is_empty() {
            self.scheduler_exhausted = true;
            self.feedback_kind = FeedbackKind::Error;
            self.feedback_text = "请至少勾选一个数学符号。".into();
            return;
        }
        self.refresh_math_probabilities(index);
        let min = deck.sample_spec.min_targets.min(items.len());
        let max = deck.sample_spec.max_targets.min(items.len());
        let count = rand::thread_rng().gen_range(min..=max);
        let picked = match choose_multiple_deck_items_from_db(
            &self.paths.database_path,
            &deck.id,
            &items,
            &self.config,
            count,
        ) {
            Ok(picked) => picked,
            Err(error) => {
                self.scheduler_exhausted = true;
                self.feedback_kind = FeedbackKind::Error;
                self.feedback_text = format!("抽取数学符号失败：{error:#}");
                return;
            }
        };
        let targets: Vec<_> = picked.into_iter().map(|(item, _)| item).collect();
        self.current_math_targets = targets.clone();
        self.scheduler_exhausted = false;
        let paths = self.paths.clone();
        self.start_model_request("正在生成数学表达式…", None, move || {
            PracticeResult::MathQuestion(
                generate_math_expression(&paths, &deck, &targets)
                    .and_then(|latex| {
                        let rendered = render_latex_formula(&latex, 30, [15, 23, 42], true)?;
                        Ok((latex, rendered))
                    })
                    .map_err(|error| format!("无法显示数学表达式：{error:#}")),
            )
        });
    }

    fn record_math_grade(&mut self, answer: &str, outcome: MathJudgeOutcome) {
        let Page::Practice(index) = self.page else {
            return;
        };
        let pairs: Vec<_> = outcome
            .item_verdicts
            .iter()
            .map(|verdict| (verdict.symbol_id.clone(), verdict.correct))
            .collect();
        if let Err(error) = record_attempts_batch_for_deck(
            &self.paths.database_path,
            &self.decks[index].id,
            answer,
            &pairs,
        ) {
            self.feedback_kind = FeedbackKind::Error;
            self.feedback_text = format!("记录逐符号结果失败：{error}");
            return;
        }
        self.feedback_text = outcome.reply.clone();
        self.feedback_kind = if outcome.all_correct {
            FeedbackKind::Correct
        } else {
            FeedbackKind::Incorrect
        };
        self.last_math_judgement = Some(outcome);
        self.current_answered = true;
        self.refresh_math_probabilities(index);
    }

    fn submit_math(&mut self, ctx: Option<egui::Context>) {
        if self.is_judging || self.current_answered {
            return;
        }
        let Some(latex) = self.current_math_latex.clone() else {
            return;
        };
        let answer = self.answer_input.trim().to_owned();
        if answer.is_empty() {
            self.feedback_kind = FeedbackKind::Error;
            self.feedback_text = "请输入整条数学表达式的英文读法。".into();
            return;
        }
        let Page::Practice(index) = self.page else {
            return;
        };
        let deck = self.decks[index].clone();
        let targets = self.current_math_targets.clone();
        let paths = self.paths.clone();
        self.start_model_request("正在逐项判定本题目标符号…", ctx, move || {
            let outcome = judge_math_expression(&paths, &deck, &latex, &targets, &answer)
                .map_err(|error| format!("判题失败：{error:#}"));
            PracticeResult::MathGrade { answer, outcome }
        });
    }

    fn adjust_math_bias(&mut self, index: usize, symbol: &str, delta: f64) {
        let deck = self.decks[index].clone();
        let current = self
            .math_bias
            .get(&deck.id)
            .and_then(|map| map.get(symbol))
            .copied()
            .unwrap_or(0.0);
        let value = self.config.clamp_user_bias(current + delta);
        if let Err(error) =
            set_user_bias_for_deck(&self.paths.database_path, &deck.id, symbol, value)
        {
            self.feedback_kind = FeedbackKind::Error;
            self.feedback_text = format!("保存用户权重失败：{error}");
        } else {
            self.math_bias
                .entry(deck.id.clone())
                .or_default()
                .insert(symbol.to_owned(), value);
            self.refresh_math_probabilities(index);
        }
    }

    pub fn apply_user_bias(&mut self, new_bias: f64) {
        let clamped = self.config.clamp_user_bias(new_bias);
        self.user_bias = clamped;
        if let (Some(deck), Some(sym)) = (self.active_deck(), self.current_symbol.as_deref()) {
            if let Err(err) =
                set_user_bias_for_deck(&self.paths.database_path, &deck.id, sym, clamped)
            {
                self.feedback_kind = FeedbackKind::Error;
                self.feedback_text = format!("保存用户权重失败：{err}");
            } else if let Ok(prob) = self.current_pool_probability(sym) {
                self.current_probability = Some(prob);
            }
        }
    }
}

fn surface() -> egui::Frame {
    egui::Frame::new()
        .fill(Color32::WHITE)
        .stroke(Stroke::new(1.0, Color32::from_rgb(226, 232, 240)))
        .corner_radius(12)
        .inner_margin(egui::Margin::same(18))
}

fn muted(text: impl Into<String>) -> RichText {
    RichText::new(text).color(Color32::from_rgb(71, 85, 105))
}

impl PracticeApp {
    fn top_navigation(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("navigation")
            .frame(
                egui::Frame::new()
                    .fill(Color32::WHITE)
                    .inner_margin(egui::Margin::same(12)),
            )
            .show(ctx, |ui| {
                let size = Vec2::new(320.0, 34.0);
                ui.add_space(2.0);
                ui.allocate_ui_with_layout(
                    Vec2::new(ui.available_width(), size.y),
                    Layout::top_down(Align::Center),
                    |ui| {
                        ui.allocate_ui_with_layout(
                            size,
                            Layout::left_to_right(Align::Center),
                            |ui| {
                                ui.spacing_mut().item_spacing.x = 8.0;
                                for (label, page) in [
                                    ("练习组", Page::Home),
                                    ("导入", Page::Add),
                                    ("浏览", Page::Browse),
                                    ("统计", Page::Stats),
                                ] {
                                    let selected = self.page == page
                                        || matches!(
                                            (page, self.page),
                                            (Page::Browse, Page::BrowseDeck(_))
                                                | (Page::Stats, Page::Mastery(_))
                                        );
                                    let fill = if selected {
                                        Color32::from_rgb(219, 234, 254)
                                    } else {
                                        Color32::from_rgb(241, 245, 249)
                                    };
                                    if ui
                                        .add_sized(
                                            [74.0, 32.0],
                                            egui::Button::new(RichText::new(label).size(15.0))
                                                .fill(fill)
                                                .corner_radius(8),
                                        )
                                        .clicked()
                                        && self.page != page
                                    {
                                        self.navigate(page);
                                    }
                                }
                            },
                        );
                    },
                );
            });
    }

    fn render_overview(&mut self, ui: &mut egui::Ui) {
        let title = match self.page {
            Page::Home => "我的练习组",
            Page::Add => "导入词组包",
            Page::Browse => "浏览词条",
            Page::BrowseDeck(index) => &self.decks[index].name,
            Page::Stats => "练习统计",
            Page::Mastery(index) => &self.decks[index].name,
            Page::Practice(_) => return,
        };
        ui.label(RichText::new(title).size(28.0).strong());
        match self.page {
            Page::Home => {
                ui.label(muted(format!("共 {} 个练习组", self.decks.len())));
                self.render_pack_import(ui);
                if self.decks.is_empty() {
                    ui.label(muted(
                        "还没有词组。请下载词组包并导入，数学表达式也需单独安装。",
                    ));
                    for warning in &self.resource_warnings {
                        ui.colored_label(Color32::DARK_RED, warning);
                    }
                    return;
                }
                let mut selected = None;
                let mut export_requested = None;
                surface().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let name_width = (ui.available_width() - 330.0).max(100.0);
                    egui::Grid::new("deck_overview")
                        .spacing([14.0, 14.0])
                        .show(ui, |ui| {
                            ui.add_sized(
                                [name_width, 24.0],
                                egui::Label::new(muted("练习组").strong()).halign(Align::Min),
                            );
                            ui.label(muted("词条数").strong());
                            ui.label(muted("掌握分数").strong());
                            ui.label(muted("操作").strong());
                            ui.end_row();
                            for (index, deck) in self.decks.iter().enumerate() {
                                ui.vertical(|ui| {
                                    ui.set_width(name_width);
                                    if ui
                                        .link(RichText::new(&deck.name).size(17.0).strong())
                                        .clicked()
                                    {
                                        selected = Some(Page::Practice(index));
                                    }
                                    ui.label(muted(&deck.description).size(13.0));
                                });
                                ui.label(deck.items.len().to_string());
                                ui.label(
                                    RichText::new(
                                        compute_deck_mastery_score(
                                            &self.paths.database_path,
                                            &deck.id,
                                        )
                                        .to_string(),
                                    )
                                    .strong(),
                                );
                                ui.horizontal(|ui| {
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("开始练习").color(Color32::WHITE),
                                            )
                                            .fill(Color32::from_rgb(37, 99, 235))
                                            .corner_radius(8)
                                            .min_size([96.0, 32.0].into()),
                                        )
                                        .clicked()
                                    {
                                        selected = Some(Page::Practice(index));
                                    }
                                    if ui
                                        .add(
                                            egui::Button::new("浏览")
                                                .min_size([48.0, 32.0].into())
                                                .corner_radius(8),
                                        )
                                        .clicked()
                                    {
                                        selected = Some(Page::BrowseDeck(index));
                                    }
                                    if ui
                                        .add_enabled(
                                            self.import_rx.is_none(),
                                            egui::Button::new("导出"),
                                        )
                                        .on_hover_text("导出为 ZIP")
                                        .clicked()
                                    {
                                        export_requested = Some(index);
                                    }
                                });
                                ui.end_row();
                            }
                        });
                });
                if let Some(index) = export_requested {
                    self.choose_export_destination(index);
                }
                if let Some(page) = selected {
                    self.navigate(page);
                }
                ui.label(muted("掌握分数暂显示为 0。"));
                if self.feedback_kind == FeedbackKind::Error {
                    ui.label(RichText::new(&self.feedback_text).color(Color32::DARK_RED));
                }
                for warning in &self.resource_warnings {
                    ui.label(RichText::new(warning).color(Color32::DARK_RED));
                }
            }
            Page::Add => {
                surface().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(muted("下载词组包后，选择 ZIP 文件安装。"));
                    self.render_pack_import(ui);
                });
            }
            Page::Browse | Page::BrowseDeck(_) => {
                let focused = match self.page {
                    Page::BrowseDeck(index) => {
                        if ui.button("返回练习组").clicked() {
                            self.navigate(Page::Home);
                            return;
                        }
                        let deck = &self.decks[index];
                        ui.label(muted(format!(
                            "{} · {} 个词条",
                            deck.description,
                            deck.items.len()
                        )));
                        Some(index)
                    }
                    _ => None,
                };
                for (index, deck) in self.decks.iter().enumerate() {
                    if focused.is_some() && focused != Some(index) {
                        continue;
                    }
                    let show_pictures = focused.is_some() && deck.mode == DeckMode::ImageVocabulary;
                    surface().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        if focused.is_none() {
                            ui.heading(&deck.name);
                        }
                        egui::Grid::new(("deck_items", index))
                            .striped(true)
                            .min_col_width(80.0)
                            .show(ui, |ui| {
                                ui.label(
                                    muted(if show_pictures { "图片" } else { "题面" }).strong(),
                                );
                                ui.label(muted("标准参考词").strong());
                                ui.label(
                                    muted(if show_pictures {
                                        "其他可接受答案"
                                    } else {
                                        "本地匹配正则列表"
                                    })
                                    .strong(),
                                );
                                ui.end_row();
                                for item in &deck.items {
                                    if let Some(image) =
                                        item.image.as_ref().filter(|_| show_pictures)
                                    {
                                        let texture = self
                                            .browse_pictures
                                            .entry(deck.asset_root.join(&image.path))
                                            .or_insert_with(|| {
                                                load_picture_texture(ui.ctx(), deck, &image.path)
                                                    .ok()
                                            });
                                        if let Some(texture) = texture {
                                            let size = texture.size_vec2();
                                            let scale =
                                                (100.0 / size.x).min(72.0 / size.y).min(1.0);
                                            ui.image((texture.id(), size * scale));
                                        } else {
                                            ui.label(muted("图片无法加载"));
                                        }
                                    } else {
                                        ui.label(RichText::new(&item.prompt).size(17.0));
                                    }
                                    ui.label(&item.canonical_name);
                                    if show_pictures {
                                        ui.label(item.aliases.join("、"));
                                    } else {
                                        ui.label(
                                            RichText::new(item.reference_answers.join("  |  "))
                                                .monospace()
                                                .size(12.5),
                                        );
                                    }
                                    ui.end_row();
                                }
                            });
                    });
                }
            }
            Page::Stats => {
                ui.label(muted("数据来自本机的练习记录。"));
                let mut selected = None;
                for (index, (deck, stats)) in self.decks.iter().zip(&self.stats).enumerate() {
                    surface().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.heading(&deck.name);
                        if ui.button("掌握度总览").clicked() {
                            selected = Some(index);
                        }
                        match stats {
                            Ok(stats) => {
                                ui.label(format!(
                                    "作答次数：{}　　练过的词条：{}　　掌握分数：{}",
                                    stats.total_attempts,
                                    stats.practiced_items,
                                    stats.mastery_score
                                ));
                            }
                            Err(err) => {
                                ui.label(
                                    RichText::new(format!("无法读取练习记录：{err:#}"))
                                        .color(Color32::DARK_RED),
                                );
                            }
                        }
                    });
                }
                if let Some(index) = selected {
                    self.navigate(Page::Mastery(index));
                }
            }
            Page::Mastery(index) => self.render_mastery(ui, index),
            Page::Practice(_) => {}
        }
    }
}

impl eframe::App for PracticeApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let mut visuals = egui::Visuals::light();
        visuals.panel_fill = Color32::from_rgb(248, 250, 252);
        ctx.set_visuals(visuals);
        self.top_navigation(ctx);

        egui::CentralPanel::default()
            .frame(
                egui::Frame::default()
                    .fill(Color32::from_rgb(248, 250, 252))
                    .inner_margin(egui::Margin::symmetric(32, 26)),
            )
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing = Vec2::new(12.0, 14.0);
                let Page::Practice(index) = self.page else {
                    egui::ScrollArea::vertical()
                        .id_salt(self.page)
                        .show(ui, |ui| self.render_overview(ui));
                    return;
                };
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.label(
                        RichText::new(&self.decks[index].name)
                            .size(24.0)
                            .strong()
                            .color(Color32::from_rgb(15, 23, 42)),
                    );
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(&self.decks[index].description)
                                .size(14.0)
                                .color(Color32::from_rgb(100, 116, 139)),
                        );
                        if let Some(prob) = self.current_probability {
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new(format!("当前随机池权重：{:.2}%", prob * 100.0))
                                        .size(12.5)
                                        .color(Color32::from_rgb(100, 116, 139)),
                                );
                            });
                        }
                    });

                    match self.decks[index].mode {
                        DeckMode::MathExpression => {
                            self.render_math_practice(ui, ctx, index);
                            return;
                        }
                        DeckMode::EmotionQuiz => {
                            self.render_emotion_practice(ui, ctx);
                            return;
                        }
                        DeckMode::SingleSymbol | DeckMode::ImageVocabulary => {}
                    }
                    let is_picture = self.decks[index].mode == DeckMode::ImageVocabulary;
                    if is_picture {
                        self.render_picture(ui, ctx, index);
                    } else {
                    let display_sym = self.current_symbol.as_deref().unwrap_or("—");
                    egui::Frame::default()
                        .fill(Color32::from_rgb(238, 244, 251))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(203, 213, 225)))
                        .corner_radius(CornerRadius::same(16))
                        .inner_margin(egui::Margin::symmetric(24, 22))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    RichText::new(display_sym)
                                        .size(64.0)
                                        .strong()
                                        .color(Color32::from_rgb(23, 50, 77)),
                                );
                            });
                        });
                    }

                    // Answer input
                    let input_enabled =
                        !self.is_judging && !self.current_answered && !self.scheduler_exhausted
                        && (!is_picture || self.picture.is_some());
                    let answer_id = ui.make_persistent_id("symbol_answer_input");
                    let response = ui.add_enabled(
                        input_enabled,
                        egui::TextEdit::singleline(&mut self.answer_input)
                            .id(answer_id)
                            .hint_text(if is_picture { "输入图片中物品的英文名称" } else { "例如：comma / question mark / left brace" })
                            .font(egui::FontId::proportional(17.5))
                            .margin(egui::Margin::symmetric(12, 10))
                            .desired_width(f32::INFINITY),
                    );

                    if self.focus_answer_next_frame && input_enabled {
                        response.request_focus();
                        self.focus_answer_next_frame = false;
                    }

                    let enter_pressed = ui.input(|i| i.key_pressed(Key::Enter));
                    if response.lost_focus() && enter_pressed && input_enabled {
                        self.submit_current(Some(ctx.clone()));
                    } else if self.current_answered && !self.is_judging && enter_pressed {
                        self.next_question();
                    }

                    // Action buttons
                    ui.horizontal(|ui| {
                        let submit_btn = ui.add_enabled(
                            input_enabled,
                            egui::Button::new(
                                RichText::new("检查答案").size(15.0).color(Color32::WHITE),
                            )
                            .fill(Color32::from_rgb(37, 99, 235))
                            .min_size(Vec2::new(128.0, 38.0)),
                        );
                        if submit_btn.clicked() {
                            self.submit_current(Some(ctx.clone()));
                        }

                        let next_label = if self.is_judging {
                            "取消并跳过"
                        } else if matches!(
                            self.feedback_kind,
                            FeedbackKind::Correct | FeedbackKind::Incorrect
                        ) {
                            "下一题"
                        } else {
                            "跳过"
                        };
                        let next_btn = ui.add_enabled(
                            !self.scheduler_exhausted || is_picture,
                            egui::Button::new(RichText::new(next_label).size(15.0))
                                .min_size(Vec2::new(110.0, 38.0)),
                        );
                        if next_btn.clicked() {
                            self.next_question();
                        }
                    });

                    // Model verdict + reply area (or status/error prompt)
                    if let Some(jg) = &self.last_judgement {
                        let (bg_fill, border_col, verdict_col) = if jg.correct {
                            (
                                Color32::from_rgb(240, 253, 244),
                                Color32::from_rgb(187, 247, 208),
                                Color32::from_rgb(21, 128, 61),
                            )
                        } else {
                            (
                                Color32::from_rgb(254, 242, 242),
                                Color32::from_rgb(254, 202, 202),
                                Color32::from_rgb(180, 35, 24),
                            )
                        };
                        egui::Frame::new()
                            .fill(bg_fill)
                            .stroke(Stroke::new(1.0, border_col))
                            .corner_radius(10)
                            .inner_margin(egui::Margin::symmetric(14, 12))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                let (header_line, detail_line) = match &jg.source {
                                    JudgeSource::RegexMatch { matched_pattern } => (
                                        "判定：正确（匹配参考答案正则）".to_string(),
                                        format!(
                                            "命中正则：{matched_pattern}（本地直接判对，未请求大模型）"
                                        ),
                                    ),
                                    JudgeSource::RegexMiss => ("判定：错误".into(), String::new()),
                                    JudgeSource::AiModel => (
                                        format!("模型判决：{}", jg.verdict_label()),
                                        format!("模型回复：{}", jg.model_reply),
                                    ),
                                };
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(header_line)
                                            .size(15.5)
                                            .strong()
                                            .color(verdict_col),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.label(
                                            RichText::new(format!(
                                                "参考答案：{}",
                                                jg.canonical_name
                                            ))
                                            .size(13.0)
                                            .color(Color32::from_rgb(71, 85, 105)),
                                        );
                                    });
                                });
                                if !is_picture && !detail_line.is_empty() {
                                ui.add_space(4.0);
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(detail_line)
                                            .size(14.5)
                                            .color(Color32::from_rgb(30, 41, 59)),
                                    )
                                    .wrap(),
                                );
                                }
                            });
                    } else {
                        let fb_color = match self.feedback_kind {
                            FeedbackKind::Neutral => Color32::from_rgb(100, 116, 139),
                            FeedbackKind::Pending => Color32::from_rgb(29, 78, 216),
                            FeedbackKind::Correct => Color32::from_rgb(21, 128, 61),
                            FeedbackKind::Incorrect | FeedbackKind::Error => {
                                Color32::from_rgb(180, 35, 24)
                            }
                        };
                        let fb_display = if self.feedback_text.is_empty() {
                            " "
                        } else {
                            &self.feedback_text
                        };
                        ui.add_sized(
                            Vec2::new(ui.available_width(), 56.0),
                            egui::Label::new(RichText::new(fb_display).size(14.5).color(fb_color))
                                .wrap(),
                        );
                    }

                    ui.separator();

                    // Signed user tendency weight: numeric value with [-] and [+] buttons
                    let (low, high) = self.config.normalized_bias_bounds();
                    let has_symbol = self.current_symbol.is_some();
                    let can_dec = has_symbol && (self.user_bias - low) > 1e-6;
                    let can_inc = has_symbol && (high - self.user_bias) > 1e-6;
                    let rounded = self.user_bias.round();
                    let val_text = if (self.user_bias - rounded).abs() < 1e-6 {
                        let iv = rounded as i32;
                        if iv > 0 {
                            format!("+{iv}")
                        } else {
                            iv.to_string()
                        }
                    } else if self.user_bias > 0.0 {
                        format!("+{:.1}", self.user_bias)
                    } else {
                        format!("{:.1}", self.user_bias)
                    };

                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("用户训练倾向权重")
                                .size(14.0)
                                .strong()
                                .color(Color32::from_rgb(30, 41, 59)),
                        );
                        ui.add_space(4.0);
                        if ui
                            .add_enabled(
                                can_dec,
                                egui::Button::new(RichText::new("-").size(16.0).strong())
                                    .min_size(Vec2::new(32.0, 28.0)),
                            )
                            .clicked()
                        {
                            self.apply_user_bias((self.user_bias - 1.0).round());
                        }

                        egui::Frame::new()
                            .fill(Color32::WHITE)
                            .stroke(Stroke::new(1.0, Color32::from_rgb(203, 213, 225)))
                            .corner_radius(6)
                            .inner_margin(egui::Margin::symmetric(12, 4))
                            .show(ui, |ui| {
                                ui.add_sized(
                                    [48.0, 20.0],
                                    egui::Label::new(
                                        RichText::new(val_text)
                                            .size(15.0)
                                            .strong()
                                            .color(Color32::from_rgb(15, 23, 42)),
                                    ),
                                );
                            });

                        if ui
                            .add_enabled(
                                can_inc,
                                egui::Button::new(RichText::new("+").size(16.0).strong())
                                    .min_size(Vec2::new(32.0, 28.0)),
                            )
                            .clicked()
                        {
                            self.apply_user_bias((self.user_bias + 1.0).round());
                        }

                        if ui
                            .add_enabled(
                                has_symbol && self.user_bias.abs() > 1e-6,
                                egui::Button::new(RichText::new("重置 0").size(12.5))
                                    .min_size(Vec2::new(56.0, 28.0)),
                            )
                            .clicked()
                        {
                            self.apply_user_bias(0.0);
                        }
                    });
                    ui.label(
                        RichText::new(format!(
                            "默认 0 表示无倾向；点击 + 优先训练，点击 - 减少出现（范围 {} ~ {:+}）",
                            low.round() as i32,
                            high.round() as i32
                        ))
                        .size(12.5)
                        .color(Color32::from_rgb(100, 116, 139)),
                    );
                });
            });
        // Process navigation and skip clicks before accepting any completed result.
        let before = self.in_flight.len();
        self.poll_judgements();
        self.poll_pack_import(ctx);
        self.render_import_conflicts(ctx);
        if self.in_flight.len() != before {
            ctx.request_repaint();
        } else if !self.in_flight.is_empty() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
    }
}

fn load_picture_texture(
    ctx: &egui::Context,
    deck: &DeckDefinition,
    relative_path: &Path,
) -> Result<egui::TextureHandle> {
    let path = deck.asset_path(relative_path)?;
    let pixels = crate::decks::decode_deck_image(&path)?;
    let size = [pixels.width() as usize, pixels.height() as usize];
    Ok(ctx.load_texture(
        relative_path.to_string_lossy(),
        egui::ColorImage::from_rgba_unmultiplied(size, pixels.as_raw()),
        egui::TextureOptions::LINEAR,
    ))
}

impl PracticeApp {
    fn render_picture(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, index: usize) {
        let Some(image) = self
            .current_symbol
            .as_deref()
            .and_then(|symbol| self.decks[index].item_for(symbol))
            .and_then(|item| item.image.as_ref())
        else {
            return;
        };
        if self.picture.is_none() && !self.scheduler_exhausted {
            match load_picture_texture(ctx, &self.decks[index], &image.path) {
                Ok(texture) => self.picture = Some(texture),
                Err(error) => {
                    self.scheduler_exhausted = true;
                    self.feedback_kind = FeedbackKind::Error;
                    self.feedback_text = format!("无法读取题目图片：{error:#}");
                }
            }
        }
        if let Some(texture) = &self.picture {
            surface().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.vertical_centered(|ui| {
                    let size = texture.size_vec2();
                    let scale = (ui.available_width() / size.x).min(280.0 / size.y).min(1.0);
                    ui.image((texture.id(), size * scale));
                });
            });
            if self.current_answered && !image.source_url.is_empty() {
                ui.horizontal_wrapped(|ui| {
                    ui.hyperlink_to(
                        format!("{} · {}", image.title, image.creator),
                        &image.source_url,
                    );
                    ui.hyperlink_to(&image.license, &image.license_url);
                });
            }
        }
    }

    fn render_emotion_practice(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.horizontal_wrapped(|ui| {
            ui.strong("出题方式");
            for mode in EmotionQuizMode::ALL {
                if ui.radio(self.emotion_mode == mode, mode.label()).clicked() {
                    self.set_emotion_mode(mode);
                }
            }
        });

        if let Some(question) = &self.emotion_question {
            let mut picked = None;
            surface().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new(&question.stem).size(19.0).strong());
                for (index, (letter, option)) in ['A', 'B', 'C', 'D']
                    .into_iter()
                    .zip(&question.options)
                    .enumerate()
                {
                    let text = format!("{letter}.  {option}");
                    if let Some(choice) = self.emotion_choice {
                        let text = if index == question.correct_index {
                            RichText::new(format!("{text}  ✓"))
                                .strong()
                                .color(Color32::from_rgb(21, 128, 61))
                        } else if index == choice {
                            RichText::new(format!("{text}  ✗"))
                                .color(Color32::from_rgb(180, 35, 24))
                        } else {
                            muted(text)
                        };
                        ui.label(text);
                    } else if ui
                        .add(
                            egui::Button::new(text).min_size(Vec2::new(ui.available_width(), 34.0)),
                        )
                        .clicked()
                    {
                        picked = Some(index);
                    }
                }
            });
            if let Some(choice) = picked {
                self.submit_emotion_choice(choice);
            }
        }

        match self.feedback_kind {
            FeedbackKind::Pending => {
                ctx.request_repaint_after(std::time::Duration::from_millis(100));
                ui.label(muted(&self.feedback_text));
            }
            FeedbackKind::Error => {
                ui.colored_label(Color32::DARK_RED, &self.feedback_text);
            }
            FeedbackKind::Correct => {
                ui.colored_label(Color32::from_rgb(21, 128, 61), "回答正确");
            }
            FeedbackKind::Incorrect => {
                ui.colored_label(Color32::from_rgb(180, 35, 24), "回答错误");
            }
            FeedbackKind::Neutral => {}
        }

        let next = if self.emotion_question.is_none() {
            "生成题目"
        } else if self.current_answered {
            "下一题"
        } else {
            "跳过"
        };
        if ui
            .add_enabled(!self.is_judging, egui::Button::new(next))
            .clicked()
        {
            self.next_question();
        }
    }

    fn render_math_practice(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, index: usize) {
        let deck = self.decks[index].clone();
        ui.horizontal(|ui| {
            ui.label(format!(
                "已选 {} 个符号",
                self.math_selected[&deck.id].len()
            ));
            if ui.button("全选").clicked() {
                self.save_math_selection(
                    index,
                    deck.items.iter().map(|item| item.prompt.clone()).collect(),
                );
            }
            if ui.button("全不选").clicked() {
                self.save_math_selection(index, HashSet::new());
            }
            if ui.button("反选").clicked() {
                let selected = &self.math_selected[&deck.id];
                let inverted = deck
                    .items
                    .iter()
                    .filter(|item| !selected.contains(&item.prompt))
                    .map(|item| item.prompt.clone())
                    .collect();
                self.save_math_selection(index, inverted);
            }
        });
        ui.horizontal(|ui| {
            if ui
                .button(if self.show_math_selector {
                    "收起符号"
                } else {
                    "调整符号"
                })
                .clicked()
            {
                self.show_math_selector = !self.show_math_selector;
            }
            if self.show_math_selector {
                ui.add(
                    egui::TextEdit::singleline(&mut self.math_search)
                        .hint_text("搜索符号、名称或 LaTeX"),
                );
            }
        });
        if self.show_math_selector {
            let query = self.math_search.trim().to_owned();
            let mut categories: Vec<(&str, Vec<&DeckItem>)> = Vec::new();
            for item in &deck.items {
                if let Some((_, items)) = categories
                    .iter_mut()
                    .find(|(name, _)| *name == item.category)
                {
                    items.push(item);
                } else {
                    categories.push((&item.category, vec![item]));
                }
            }
            egui::ScrollArea::vertical()
                .id_salt("math-symbols")
                .max_height(230.0)
                .show(ui, |ui| {
                    let mut has_matches = false;
                    for (category, items) in categories {
                        let visible: Vec<_> = items
                            .iter()
                            .copied()
                            .filter(|item| item.matches_search_query(&query))
                            .collect();
                        if visible.is_empty() {
                            continue;
                        }
                        has_matches = true;
                        let id = ui.make_persistent_id((&deck.id, category, query.is_empty()));
                        let heading = if category.is_empty() {
                            "未分类"
                        } else {
                            category
                        };
                        let selected = items
                            .iter()
                            .filter(|item| self.math_selected[&deck.id].contains(&item.prompt))
                            .count();
                        egui::collapsing_header::CollapsingState::load_with_default_open(
                            ui.ctx(),
                            id,
                            !query.is_empty(),
                        )
                        .show_header(ui, |ui| {
                            ui.strong(heading);
                            ui.label(format!("{selected}/{}", items.len()));
                            if ui
                                .add_enabled(
                                    selected < items.len(),
                                    egui::Button::new("全选").small(),
                                )
                                .on_hover_text("勾选此分类中的全部符号")
                                .clicked()
                            {
                                self.set_math_category_selected(index, category, true);
                            }
                            if ui
                                .add_enabled(selected > 0, egui::Button::new("全不选").small())
                                .on_hover_text("清除此分类中的全部勾选")
                                .clicked()
                            {
                                self.set_math_category_selected(index, category, false);
                            }
                        })
                        .body(|ui| {
                            for item in visible {
                                let mut selected =
                                    self.math_selected[&deck.id].contains(&item.prompt);
                                ui.horizontal_wrapped(|ui| {
                                    if ui
                                        .checkbox(&mut selected, item.display_title())
                                        .on_hover_text(&item.latex)
                                        .changed()
                                    {
                                        self.set_math_symbol_selected(
                                            index,
                                            &item.prompt,
                                            selected,
                                        );
                                    }
                                    if selected {
                                        let probability = self
                                            .math_pool_probabilities
                                            .get(&item.prompt)
                                            .copied()
                                            .unwrap_or(0.0);
                                        ui.label(format!("{:.1}%", probability * 100.0));
                                    }
                                    self.render_math_bias(ui, index, &item.prompt);
                                });
                            }
                        });
                    }
                    if !has_matches {
                        ui.label(muted("没有匹配的符号"));
                    }
                });
        }
        if self.math_texture.is_none() {
            if let Some(rendered) = self.rendered_math.take() {
                self.math_texture = Some(ctx.load_texture(
                    "math-expression",
                    rendered.to_color_image(),
                    egui::TextureOptions::LINEAR,
                ));
            }
        }
        if let Some(texture) = &self.math_texture {
            surface().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.vertical_centered(|ui| {
                    let size = texture.size_vec2() / 2.0;
                    let scale = (ui.available_width() / size.x).min(1.0);
                    ui.add(egui::Image::new((texture.id(), size * scale)));
                });
            });
        }
        let can_answer =
            self.current_math_latex.is_some() && !self.is_judging && !self.current_answered;
        ui.add_enabled(
            can_answer,
            egui::TextEdit::multiline(&mut self.answer_input)
                .hint_text("用英文写出整个数学表达式的读法")
                .desired_rows(3)
                .desired_width(f32::INFINITY),
        );
        ui.horizontal(|ui| {
            if ui
                .add_enabled(can_answer, egui::Button::new("检查答案"))
                .clicked()
            {
                self.submit_current(Some(ctx.clone()));
            }
            let next = if self.current_math_latex.is_none() {
                "生成题目"
            } else if self.current_answered {
                "下一题"
            } else {
                "跳过"
            };
            if ui
                .add_enabled(
                    !self.is_judging && !self.math_selected[&deck.id].is_empty(),
                    egui::Button::new(next),
                )
                .clicked()
            {
                self.next_question();
            }
        });
        if let Some(judgement) = self.last_math_judgement.clone() {
            surface().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.strong("参考读法：");
                ui.label(if judgement.reference_reading.is_empty() {
                    "模型未提供"
                } else {
                    &judgement.reference_reading
                });
                ui.separator();
                ui.strong("AI 反馈：");
                ui.label(&judgement.reply);

                for (correct, title, color) in [
                    (true, "正确选项：", Color32::from_rgb(21, 128, 61)),
                    (false, "错误选项：", Color32::from_rgb(180, 35, 24)),
                ] {
                    ui.separator();
                    ui.label(RichText::new(title).strong().color(color));
                    let mut has_items = false;
                    for verdict in judgement
                        .item_verdicts
                        .iter()
                        .filter(|verdict| verdict.correct == correct)
                    {
                        has_items = true;
                        let label = deck
                            .item_for(&verdict.symbol_id)
                            .map_or(verdict.symbol_id.as_str(), DeckItem::display_title);
                        ui.horizontal_wrapped(|ui| {
                            ui.strong(label);
                            self.render_math_bias(ui, index, &verdict.symbol_id);
                        });
                        if !correct && !verdict.note.is_empty() {
                            ui.label(muted(&verdict.note));
                        }
                    }
                    if !has_items {
                        ui.label(muted("无"));
                    }
                }
            });
        }
        if self.is_judging {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
            ui.label(muted(&self.feedback_text));
        } else if self.feedback_kind == FeedbackKind::Error {
            ui.colored_label(Color32::DARK_RED, &self.feedback_text);
        }
    }

    fn render_math_bias(&mut self, ui: &mut egui::Ui, index: usize, symbol: &str) {
        let deck_id = &self.decks[index].id;
        let bias = self
            .math_bias
            .get(deck_id)
            .and_then(|map| map.get(symbol))
            .copied()
            .unwrap_or(0.0);
        let (min, max) = self.config.normalized_bias_bounds();
        if ui.add_enabled(bias > min, egui::Button::new("−")).clicked() {
            self.adjust_math_bias(index, symbol, -1.0);
        }
        ui.label(format!("倾向 {bias:+.1}"));
        if ui.add_enabled(bias < max, egui::Button::new("+")).clicked() {
            self.adjust_math_bias(index, symbol, 1.0);
        }
    }
}

fn candidate_cjk_font_paths() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(windir) = env::var_os("WINDIR").or_else(|| env::var_os("SystemRoot")) {
        let fonts_dir = PathBuf::from(windir).join("Fonts");
        for name in ["msyh.ttc", "Deng.ttf", "simhei.ttf", "simsun.ttc"] {
            candidates.push(fonts_dir.join(name));
        }
    }
    for unix_path in [
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ] {
        candidates.push(PathBuf::from(unix_path));
    }
    candidates
}

/// Appends a CJK system font as a fallback after egui's built-in Western proportional/monospace fonts
/// so English punctuation glyphs (`–`, `—`, quotes, braces) keep crisp Latin proportions while
/// all Simplified Chinese UI text renders natively without tofu.
pub fn configure_cjk_fonts(ctx: &egui::Context) {
    for path in candidate_cjk_font_paths() {
        if let Ok(bytes) = fs::read(&path) {
            let mut fonts = FontDefinitions::default();
            fonts.font_data.insert(
                "system_cjk".to_owned(),
                Arc::from(FontData::from_owned(bytes)),
            );
            if let Some(family) = fonts.families.get_mut(&FontFamily::Proportional) {
                family.push("system_cjk".to_owned());
            }
            if let Some(family) = fonts.families.get_mut(&FontFamily::Monospace) {
                family.push("system_cjk".to_owned());
            }
            ctx.set_fonts(fonts);
            break;
        }
    }
}

pub fn run_gui() -> Result<()> {
    let paths = RuntimePaths::from_env();
    let app_state = PracticeApp::new(paths)?;
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("EnglishPractice")
            .with_inner_size([760.0, 620.0])
            .with_min_inner_size([520.0, 420.0]),
        ..Default::default()
    };

    eframe::run_native(
        "EnglishPractice",
        options,
        Box::new(|cc| {
            configure_cjk_fonts(&cc.egui_ctx);
            Ok(Box::new(app_state))
        }),
    )
    .map_err(|e| anyhow::anyhow!("启动桌面窗口失败：{e}"))?;

    Ok(())
}

use super::*;

#[cfg(test)]
mod tests;

impl PracticeApp {
    fn reset_grouped_round(&mut self) {
        self.active_request_id = None;
        self.is_judging = false;
        self.grouped_round = None;
        self.current_symbol = None;
        self.current_probability = None;
        self.current_answered = false;
        self.answer_input.clear();
        self.feedback_text.clear();
        self.feedback_kind = FeedbackKind::Neutral;
    }

    pub(super) fn next_grouped_question(&mut self, index: usize) {
        self.answer_input.clear();
        self.feedback_text.clear();
        self.feedback_kind = FeedbackKind::Neutral;
        self.current_probability = None;
        self.grouped_round = None;
        self.current_symbol = None;
        let deck = self.decks[index].clone();
        let candidates = deck
            .items
            .iter()
            .filter(|item| {
                self.grouped_category.is_empty() || item.category == self.grouped_category
            })
            .cloned()
            .collect::<Vec<_>>();
        let (target, probability) = match choose_deck_item_from_db(
            &self.paths.database_path,
            &deck.id,
            &candidates,
            &self.config,
        ) {
            Ok(picked) => picked,
            Err(error) => {
                self.feedback_kind = FeedbackKind::Error;
                self.feedback_text = format!("抽取目标词失败：{error:#}");
                return;
            }
        };
        let paths = self.paths.clone();
        let mode = self.grouped_mode;
        self.current_probability = Some(probability);
        self.start_model_request("正在出题并检查四个选项…", None, move || {
            PracticeResult::GroupedRound(
                generate_grouped_round(&paths, &deck, &target, mode)
                    .map_err(|error| format!("生成题目失败，未记录本题：{error:#}")),
            )
        });
    }

    pub(super) fn submit_grouped_answer(&mut self) {
        if self.is_judging || self.current_answered {
            return;
        }
        let Some(round) = &self.grouped_round else {
            return;
        };
        let question = &round.question;
        let Some(deck) = self.active_deck() else {
            return;
        };
        let Some(item) = deck.item_for(&question.word) else {
            return;
        };
        let answer = self.answer_input.trim();
        if answer.is_empty() {
            self.feedback_text = "请输入规定的英文词语。".into();
            self.feedback_kind = FeedbackKind::Error;
            return;
        }
        let correct = item.matches_answer(answer).is_some();
        if let Err(error) = record_attempt_for_deck(
            &self.paths.database_path,
            &deck.id,
            &item.prompt,
            answer,
            correct,
        ) {
            self.feedback_kind = FeedbackKind::Error;
            self.feedback_text = format!("保存练习结果失败：{error:#}");
            return;
        }
        self.feedback_text = format!(
            "{}：{}\n{}\n{}",
            if correct { "正确" } else { "正确答案" },
            item.canonical_name,
            item.hint.as_deref().unwrap_or(""),
            question.explanation
        );
        self.feedback_kind = if correct {
            FeedbackKind::Correct
        } else {
            FeedbackKind::Incorrect
        };
        self.current_answered = true;
    }

    pub(super) fn render_grouped_practice(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        index: usize,
    ) {
        let mut changed = false;
        ui.horizontal_wrapped(|ui| {
            ui.strong("出题方式");
            for mode in GroupedQuizMode::ALL {
                if ui
                    .radio_value(&mut self.grouped_mode, mode, mode.label())
                    .changed()
                {
                    changed = true;
                }
            }
        });
        let categories = self.decks[index]
            .items
            .iter()
            .map(|item| item.category.clone())
            .collect::<std::collections::BTreeSet<_>>();
        ui.horizontal_wrapped(|ui| {
            ui.label("练习大类");
            egui::ComboBox::from_id_salt("grouped_category")
                .selected_text(if self.grouped_category.is_empty() {
                    "按练习情况抽词"
                } else {
                    &self.grouped_category
                })
                .show_ui(ui, |ui| {
                    changed |= ui
                        .selectable_value(
                            &mut self.grouped_category,
                            String::new(),
                            "按练习情况抽词",
                        )
                        .changed();
                    for category in categories {
                        changed |= ui
                            .selectable_value(
                                &mut self.grouped_category,
                                category.clone(),
                                category,
                            )
                            .changed();
                    }
                });
        });
        if changed {
            self.reset_grouped_round();
        }
        ui.label(muted(
            "按每个词的练习记录抽取目标，每题一对三错。填空只填写缺失词；情境和定义题点击选项。",
        ));
        let mut picked = None;
        let mut submit = false;
        if let Some(round) = &self.grouped_round {
            ui.strong(format!("{} · {}", round.category, round.mode.label()));
            let question = &round.question;
            surface().show(ui, |ui| {
                ui.label(RichText::new(&question.stem).size(19.0).strong());
                if round.mode == GroupedQuizMode::Sentence {
                    let words = question
                        .options
                        .iter()
                        .filter_map(|word| self.decks[index].item_for(word))
                        .map(|item| {
                            if item.aliases.is_empty() {
                                item.canonical_name.clone()
                            } else {
                                format!("{} / {}", item.canonical_name, item.aliases.join(" / "))
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(" · ");
                    ui.label(muted(format!("本组词语：{words}")));
                    ui.add_enabled_ui(!self.current_answered, |ui| {
                        let input = ui.add(
                            egui::TextEdit::singleline(&mut self.answer_input)
                                .hint_text("填入英文词语"),
                        );
                        if self.focus_answer_next_frame {
                            input.request_focus();
                            self.focus_answer_next_frame = false;
                        }
                        submit = ui.button("提交").clicked()
                            || (input.lost_focus()
                                && ui.input(|input| input.key_pressed(egui::Key::Enter)));
                    });
                } else {
                    for word in &question.options {
                        if let Some(item) = self.decks[index].item_for(word) {
                            let text = if item.aliases.is_empty() {
                                item.canonical_name.clone()
                            } else {
                                format!("{} / {}", item.canonical_name, item.aliases.join(" / "))
                            };
                            if ui
                                .add_enabled(
                                    !self.current_answered,
                                    egui::Button::new(text)
                                        .min_size(Vec2::new(ui.available_width(), 34.0)),
                                )
                                .clicked()
                            {
                                picked = Some(item.canonical_name.clone());
                            }
                        }
                    }
                }
            });
        }
        if let Some(answer) = picked {
            self.answer_input = answer;
            submit = true;
        }
        if submit {
            self.submit_grouped_answer();
        }
        let color = match self.feedback_kind {
            FeedbackKind::Correct => Color32::from_rgb(21, 128, 61),
            FeedbackKind::Incorrect | FeedbackKind::Error => Color32::from_rgb(180, 35, 24),
            _ => Color32::from_rgb(71, 85, 105),
        };
        if !self.feedback_text.is_empty() {
            ui.colored_label(color, &self.feedback_text);
        }
        if self.is_judging {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        let label = if self.grouped_round.is_none() {
            "生成题目"
        } else if self.current_answered {
            "下一题"
        } else {
            "跳过此题"
        };
        if ui
            .add_enabled(!self.is_judging, egui::Button::new(label))
            .clicked()
        {
            self.next_question();
        }
        if self.is_judging && ui.button("取消本次出题").clicked() {
            self.reset_grouped_round();
        }
    }
}

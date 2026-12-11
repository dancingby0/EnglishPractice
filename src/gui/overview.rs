//! Presentation and controls for the read-only mastery summaries.

use eframe::egui::{self, Color32, CornerRadius, RichText, Vec2};

use crate::config::{AppConfig, DEFAULT_HISTORY_LIMIT};
use crate::scheduler::SymbolMasteryRow;

use super::SECONDARY;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum MasterySort {
    #[default]
    ProjectedWeight,
    Accuracy,
    Catalog,
}

impl MasterySort {
    fn label(self) -> &'static str {
        match self {
            Self::ProjectedWeight => "预计权重降序",
            Self::Accuracy => "正确率升序",
            Self::Catalog => "符号默认顺序",
        }
    }

    pub(super) fn sort(self, rows: &mut [SymbolMasteryRow]) {
        match self {
            Self::ProjectedWeight => rows.sort_by(|a, b| {
                b.probability
                    .projected_probability
                    .total_cmp(&a.probability.projected_probability)
            }),
            // Unpracticed symbols don't have an accuracy; keep them after the measured rows.
            Self::Accuracy => rows.sort_by(|a, b| {
                a.recent_accuracy
                    .unwrap_or(f64::INFINITY)
                    .total_cmp(&b.recent_accuracy.unwrap_or(f64::INFINITY))
            }),
            Self::Catalog => {}
        }
    }
}

#[derive(Default)]
pub(super) struct MasteryOverview {
    sort: MasterySort,
    filter: String,
}

pub(super) enum OverviewAction {
    Bias(String, f64),
    Practice(String),
}

impl MasteryOverview {
    pub(super) fn show(
        &mut self,
        ui: &mut egui::Ui,
        config: &AppConfig,
        total_attempts: Option<u64>,
        mut rows: Vec<SymbolMasteryRow>,
        can_target: bool,
    ) -> Option<OverviewAction> {
        let practiced = rows
            .iter()
            .filter(|row| row.recent_accuracy.is_some())
            .count();
        let total = total_attempts.map_or_else(|| "未知".into(), |n| n.to_string());
        ui.strong(format!(
            "已练 {practiced} / {} 个符号    ·    总作答 {total} 次",
            rows.len()
        ));
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.filter)
                    .desired_width(180.0)
                    .hint_text("筛选符号或英文名"),
            );
            egui::ComboBox::from_id_salt("mastery_sort")
                .selected_text(self.sort.label())
                .show_ui(ui, |ui| {
                    for sort in [
                        MasterySort::ProjectedWeight,
                        MasterySort::Accuracy,
                        MasterySort::Catalog,
                    ] {
                        ui.selectable_value(&mut self.sort, sort, sort.label());
                    }
                });
        });

        let filter = self.filter.trim().to_ascii_lowercase();
        rows.retain(|row| {
            row.symbol.to_ascii_lowercase().contains(&filter)
                || row.canonical_name.to_ascii_lowercase().contains(&filter)
        });
        self.sort.sort(&mut rows);
        if rows.is_empty() {
            ui.label(RichText::new("没有匹配的符号。").color(SECONDARY));
            return None;
        }

        let slot_count = config.history_limit.clamp(1, DEFAULT_HISTORY_LIMIT);
        let spacing = 8.0;
        let base_columns = [142.0, 91.0, 78.0, 75.0, 38.0];
        // Leave room for the scroll bar and keep fixed columns consistent when filtering.
        let extra =
            (ui.available_width() - base_columns.into_iter().sum::<f32>() - 4.0 * spacing - 12.0)
                .max(0.0);
        let columns: [f32; 5] = [0.42, 0.22, 0.17, 0.14, 0.05].map(|share| share * extra);
        let columns: [f32; 5] = std::array::from_fn(|i| base_columns[i] + columns[i]);
        let bounds = config.normalized_bias_bounds();
        let mut action = None;

        egui::ScrollArea::vertical()
            .id_salt("mastery_list")
            .show(ui, |ui| {
                egui::Grid::new("mastery_grid")
                    .striped(true)
                    .spacing([spacing, 7.0])
                    .show(ui, |ui| {
                        for (title, width) in [
                            "符号 / 英文名",
                            &format!("最近 {slot_count} 槽"),
                            "预计权重",
                            "倾向调整",
                            "定向",
                        ]
                        .into_iter()
                        .zip(columns)
                        {
                            ui.horizontal(|ui| {
                                ui.set_min_width(width);
                                ui.strong(title);
                            });
                        }
                        ui.end_row();
                        for row in rows {
                            if let Some(next) =
                                show_row(ui, row, columns, slot_count, bounds, can_target)
                            {
                                action = Some(next);
                            }
                            ui.end_row();
                        }
                    });
            });
        action
    }
}

fn show_row(
    ui: &mut egui::Ui,
    row: SymbolMasteryRow,
    columns: [f32; 5],
    slot_count: usize,
    (low, high): (f64, f64),
    can_target: bool,
) -> Option<OverviewAction> {
    let mut action = None;
    ui.horizontal(|ui| {
        ui.set_min_width(columns[0]);
        ui.add_sized(
            [22.0, 24.0],
            egui::Label::new(RichText::new(&row.symbol).size(17.0).strong()),
        );
        ui.label(&row.canonical_name);
    });
    let tooltip = row.recent_accuracy.map_or_else(
        || "还没有作答记录".to_owned(),
        |acc| {
            format!(
                "最近正确率：{:.0}%（按最近 {} 槽的作答计）",
                acc * 100.0,
                row.slots.len()
            )
        },
    );
    ui.horizontal(|ui| {
        ui.set_min_width(columns[1]);
        ui.spacing_mut().item_spacing.x = 2.0;
        for slot in row.slots.into_iter().take(slot_count) {
            let (rect, _) = ui.allocate_exact_size(Vec2::splat(7.0), egui::Sense::hover());
            let color = match slot {
                Some(true) => Color32::from_rgb(22, 163, 74),
                Some(false) => Color32::from_rgb(220, 60, 50),
                None => Color32::from_rgb(216, 224, 235),
            };
            ui.painter().rect_filled(rect, CornerRadius::same(2), color);
        }
    })
    .response
    .on_hover_text(tooltip);
    ui.horizontal(|ui| {
        ui.set_min_width(columns[2]);
        ui.label(format!(
            "{:.2}%",
            row.probability.projected_probability * 100.0
        ));
        if row.probability.in_cooldown {
            ui.label(RichText::new("冷却").size(11.0).color(SECONDARY))
                .on_hover_text("当前抽中概率为 0；此处显示该符号解除冷却后的预计权重。");
        }
    });
    ui.horizontal(|ui| {
        ui.set_min_width(columns[3]);
        ui.spacing_mut().item_spacing.x = 3.0;
        if ui
            .add_enabled(row.user_bias > low, egui::Button::new("−"))
            .clicked()
        {
            action = Some(OverviewAction::Bias(
                row.symbol.clone(),
                row.user_bias - 1.0,
            ));
        }
        ui.add_sized([23.0, 20.0], egui::Label::new(format!("{}", row.user_bias)));
        if ui
            .add_enabled(row.user_bias < high, egui::Button::new("+"))
            .clicked()
        {
            action = Some(OverviewAction::Bias(
                row.symbol.clone(),
                row.user_bias + 1.0,
            ));
        }
    });
    ui.horizontal(|ui| {
        ui.set_min_width(columns[4]);
        if ui
            .add_enabled(can_target, egui::Button::new("练习").small())
            .on_hover_text(format!("定向练习 {}", row.canonical_name))
            .clicked()
        {
            action = Some(OverviewAction::Practice(row.symbol));
        }
    });
    action
}

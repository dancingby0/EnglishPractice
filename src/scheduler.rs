//! Slot-based forgetting-curve scheduler with signed user tendency and normalized random pool.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{bail, Result};
use rand::distributions::WeightedIndex;
use rand::prelude::*;

use crate::config::{
    AppConfig, DEFAULT_FORGETTING_HALF_LIFE_DAYS, DEFAULT_UNSEEN_PRIOR, DEFAULT_USER_BIAS_SCALE,
};
use crate::decks::{DeckItem, PracticeItem};
use crate::history::{
    current_unix_seconds, load_deck_scheduler_snapshot, AttemptRecord, SchedulerSnapshot,
};

/// Small positive floor so 10 fresh correct answers retain a tiny non-zero sampling chance
/// instead of permanently turning into a hard exclusion.
pub const MIN_SLOT_WEIGHT: f64 = 0.02;
const SECONDS_PER_DAY: f64 = 86_400.0;

/// Adaptive recent-exclusion window across the entire scheduler algorithm based on active candidate pool size:
/// - `< 5` items: `0` (hard recent-exclusion completely disabled)
/// - `5..10` items: capped at `3`
/// - `10..15` items: capped at `5`
/// - `>= 15` items: full `configured_exclusion` (default `10`), always `< candidate_count`
pub fn effective_recent_exclusion(candidate_count: usize, configured_exclusion: usize) -> usize {
    if candidate_count < 5 {
        0
    } else if candidate_count < 10 {
        configured_exclusion.min(3)
    } else if candidate_count < 15 {
        configured_exclusion.min(5)
    } else {
        configured_exclusion.min(candidate_count - 1)
    }
}

/// Computes the unnormalized raw weight of a single item before hard recent-exclusion.
///
/// Exact user-specified model:
/// 1. Each item has N = history_limit memory slots (default 10; only the latest N attempts
///    participate, older attempts are forgotten).
/// 2. Empty slots carry base weight u = unseen_prior (u > 1.0, default 3.0).
/// 3. Each real attempt has outcome e = 0.0 (correct) or 1.0 (incorrect), and exponential
///    forgetting factor d = 2^(-elapsed_days / half_life_days) in (0, 1].
///    Its slot weight interpolates from e back toward u as time passes:
///    s_k = d * e + (1 - d) * u.
///    Thus as elapsed_days -> inf, d -> 0 and s_k -> u (approaching an empty slot!).
/// 4. The N slots combine via average base = max(MIN_SLOT_WEIGHT, (sum s_k) / N),
///    multiplied by the signed user tendency multiplier 2^(user_bias / user_bias_scale)
///    (user_bias == 0 => 1.0, > 0 => higher priority, < 0 => lower priority).
pub fn compute_symbol_raw_weight(
    attempts: &[AttemptRecord],
    user_bias: f64,
    config: &AppConfig,
    now: f64,
) -> f64 {
    let n = config.history_limit.clamp(1, 10_000);
    let u = if config.unseen_prior.is_finite() && config.unseen_prior > 1.0 {
        config.unseen_prior
    } else {
        DEFAULT_UNSEEN_PRIOR
    };
    let half_life_days =
        if config.forgetting_half_life_days.is_finite() && config.forgetting_half_life_days > 0.0 {
            config.forgetting_half_life_days.max(0.01)
        } else {
            DEFAULT_FORGETTING_HALF_LIFE_DAYS
        };
    let safe_now = if now.is_finite() { now } else { 0.0 };

    let mut slot_sum = 0.0_f64;
    let mut filled_slots = 0usize;

    for attempt in attempts.iter().take(n) {
        filled_slots += 1;
        let ts = if attempt.timestamp.is_finite() {
            attempt.timestamp
        } else {
            safe_now
        };
        let elapsed_days = (safe_now - ts).max(0.0) / SECONDS_PER_DAY;
        let d = 2.0_f64.powf(-elapsed_days / half_life_days);
        let e = if attempt.correct { 0.0 } else { 1.0 };
        let s_k = d * e + (1.0 - d) * u;
        slot_sum += s_k;
    }

    let empty_slots = n - filled_slots;
    slot_sum += (empty_slots as f64) * u;

    let base = (slot_sum / (n as f64)).max(MIN_SLOT_WEIGHT);

    let clamped_bias = config.clamp_user_bias(user_bias);
    let scale = if config.user_bias_scale.is_finite() && config.user_bias_scale > 0.0 {
        config.user_bias_scale.max(0.1)
    } else {
        DEFAULT_USER_BIAS_SCALE
    };

    base * 2.0_f64.powf(clamped_bias / scale)
}

/// Computes normalized sampling probabilities across any `PracticeItem` slice such that
/// eligible weights sum to 1.0.
pub fn calculate_item_normalized_weights<'a, T: PracticeItem>(
    catalog: &'a [T],
    snapshot: &SchedulerSnapshot,
    config: &AppConfig,
    now: f64,
) -> Result<BTreeMap<&'a str, f64>> {
    if catalog.is_empty() {
        bail!("词组题库为空，无法抽题。");
    }

    let mut weights: BTreeMap<&'a str, f64> = BTreeMap::new();
    let mut excluded_count = 0usize;

    for entry in catalog {
        let key = entry.item_key();
        if snapshot.recent_excluded_symbols.contains(key) {
            excluded_count += 1;
            weights.insert(key, 0.0);
        } else {
            let attempts = snapshot
                .attempts_by_symbol
                .get(key)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let bias = snapshot
                .user_bias_by_symbol
                .get(key)
                .copied()
                .unwrap_or(0.0);
            let raw = compute_symbol_raw_weight(attempts, bias, config, now);
            weights.insert(key, raw);
        }
    }

    let total: f64 = weights.values().copied().sum();
    if !total.is_finite() || total <= 0.0 {
        bail!(
            "最近出题排除窗口覆盖了全部词条（已排除 {excluded_count}/{} 个词条），请调小 recent_exclusion 配置。",
            catalog.len()
        );
    }

    for w in weights.values_mut() {
        if *w > 0.0 {
            *w /= total;
        } else {
            *w = 0.0;
        }
    }

    Ok(weights)
}

pub fn choose_item_with_rng<'a, T: PracticeItem, R: Rng + ?Sized>(
    catalog: &'a [T],
    snapshot: &SchedulerSnapshot,
    config: &AppConfig,
    now: f64,
    rng: &mut R,
) -> Result<(&'a T, f64)> {
    choose_item_excluding_with_rng(catalog, snapshot, config, now, None, rng)
}

fn choose_item_excluding_with_rng<'a, T: PracticeItem, R: Rng + ?Sized>(
    catalog: &'a [T],
    snapshot: &SchedulerSnapshot,
    config: &AppConfig,
    now: f64,
    exclude: Option<&str>,
    rng: &mut R,
) -> Result<(&'a T, f64)> {
    let probs = calculate_item_normalized_weights(catalog, snapshot, config, now)?;

    let mut eligible_items: Vec<&'a T> = Vec::with_capacity(catalog.len());
    let mut eligible_probs: Vec<f64> = Vec::with_capacity(catalog.len());

    for entry in catalog {
        let p = probs.get(entry.item_key()).copied().unwrap_or(0.0);
        if p > 0.0 {
            eligible_items.push(entry);
            eligible_probs.push(p);
        }
    }

    if eligible_items.len() > 1 {
        if let Some(i) = eligible_items
            .iter()
            .position(|item| Some(item.item_key()) == exclude)
        {
            eligible_items.remove(i);
            eligible_probs.remove(i);
        }
    }
    let dist = WeightedIndex::new(&eligible_probs)
        .map_err(|_| anyhow::anyhow!("无法构建加权随机池：没有可抽取的正权重词条。"))?;

    let idx = dist.sample(rng);
    Ok((eligible_items[idx], eligible_probs[idx]))
}

/// Samples up to `target_count` distinct items without replacement from `catalog` according to
/// their normalized forgetting-curve + user-bias weights.
///
/// Returns fewer items if the recent-exclusion window leaves a smaller eligible pool.
pub fn choose_multiple_items_with_rng<'a, T: PracticeItem, R: Rng + ?Sized>(
    catalog: &'a [T],
    snapshot: &SchedulerSnapshot,
    config: &AppConfig,
    now: f64,
    target_count: usize,
    rng: &mut R,
) -> Result<Vec<(&'a T, f64)>> {
    if catalog.is_empty() {
        bail!("请至少勾选 1 个参与练习的符号。");
    }
    let want = target_count.clamp(1, catalog.len());

    let mut raw_weights: Vec<f64> = Vec::with_capacity(catalog.len());
    let mut active_weights: Vec<f64> = Vec::with_capacity(catalog.len());
    for entry in catalog {
        let key = entry.item_key();
        let attempts = snapshot
            .attempts_by_symbol
            .get(key)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let bias = snapshot
            .user_bias_by_symbol
            .get(key)
            .copied()
            .unwrap_or(0.0);
        let raw = compute_symbol_raw_weight(attempts, bias, config, now);
        raw_weights.push(raw);
        if snapshot.recent_excluded_symbols.contains(key) {
            active_weights.push(0.0);
        } else {
            active_weights.push(raw);
        }
    }

    let active_count = active_weights
        .iter()
        .filter(|&&weight| weight > 0.0)
        .count();
    let (weights, want) = if active_count == 0 {
        (&raw_weights, want)
    } else {
        (&active_weights, want.min(active_count))
    };
    let total: f64 = weights.iter().sum();

    let mut chosen_mask = vec![false; catalog.len()];
    let mut picked_out: Vec<(&'a T, f64)> = Vec::with_capacity(want);

    for _ in 0..want {
        let step_weights =
            weights.iter().enumerate().map(
                |(i, &weight)| {
                    if chosen_mask[i] {
                        0.0
                    } else {
                        weight
                    }
                },
            );

        let dist = WeightedIndex::new(step_weights)
            .map_err(|_| anyhow::anyhow!("无法构建多符号加权随机池：没有可抽取的正权重符号。"))?;
        let idx = dist.sample(rng);
        chosen_mask[idx] = true;
        picked_out.push((&catalog[idx], weights[idx] / total));
    }

    Ok(picked_out)
}

/// Loads deck-scoped history from SQLite and draws the next `DeckItem` along with its pool probability.
pub fn choose_deck_item_from_db(
    database_path: &Path,
    deck_id: &str,
    items: &[DeckItem],
    config: &AppConfig,
) -> Result<(DeckItem, f64)> {
    choose_deck_item_excluding_from_db(database_path, deck_id, items, config, None)
}

pub(crate) fn choose_deck_item_excluding_from_db(
    database_path: &Path,
    deck_id: &str,
    items: &[DeckItem],
    config: &AppConfig,
    exclude: Option<&str>,
) -> Result<(DeckItem, f64)> {
    let now = current_unix_seconds();
    let effective_exclusion = effective_recent_exclusion(items.len(), config.recent_exclusion);
    let snapshot = load_deck_scheduler_snapshot(
        database_path,
        deck_id,
        items,
        config.history_limit.clamp(1, 10_000),
        effective_exclusion,
    )?;
    let mut rng = rand::thread_rng();
    let (picked, prob) =
        choose_item_excluding_with_rng(items, &snapshot, config, now, exclude, &mut rng)?;
    Ok((picked.clone(), prob))
}

/// Loads deck-scoped history for `selected_items` (using adaptive recent-exclusion on `selected_items.len()`)
/// and draws `target_count` distinct items without replacement.
pub fn choose_multiple_deck_items_from_db(
    database_path: &Path,
    deck_id: &str,
    selected_items: &[DeckItem],
    config: &AppConfig,
    target_count: usize,
) -> Result<Vec<(DeckItem, f64)>> {
    if selected_items.is_empty() {
        bail!("请至少勾选 1 个参与练习的数学符号。");
    }
    let now = current_unix_seconds();
    let effective_exclusion =
        effective_recent_exclusion(selected_items.len(), config.recent_exclusion);
    let snapshot = load_deck_scheduler_snapshot(
        database_path,
        deck_id,
        selected_items,
        config.history_limit.clamp(1, 10_000),
        effective_exclusion,
    )?;
    let mut rng = rand::thread_rng();
    let picked = choose_multiple_items_with_rng(
        selected_items,
        &snapshot,
        config,
        now,
        target_count,
        &mut rng,
    )?;
    Ok(picked
        .into_iter()
        .map(|(item, prob)| (item.clone(), prob))
        .collect())
}

/// Computes normalized pool probabilities for every item in `selected_items` (gracefully relaxing
/// exclusion if all selected items were recently excluded).
pub fn compute_deck_pool_probabilities_from_db(
    database_path: &Path,
    deck_id: &str,
    selected_items: &[DeckItem],
    config: &AppConfig,
) -> Result<BTreeMap<String, f64>> {
    if selected_items.is_empty() {
        return Ok(BTreeMap::new());
    }
    let now = current_unix_seconds();
    let effective_exclusion =
        effective_recent_exclusion(selected_items.len(), config.recent_exclusion);
    let snapshot = load_deck_scheduler_snapshot(
        database_path,
        deck_id,
        selected_items,
        config.history_limit.clamp(1, 10_000),
        effective_exclusion,
    )?;
    match calculate_item_normalized_weights(selected_items, &snapshot, config, now) {
        Ok(borrowed) => Ok(borrowed
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect()),
        Err(_) => {
            let mut relaxed = snapshot;
            relaxed.recent_excluded_symbols.clear();
            let borrowed =
                calculate_item_normalized_weights(selected_items, &relaxed, config, now)?;
            Ok(borrowed
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect())
        }
    }
}

/// Recomputes a single item's normalized probability within a deck's pool.
pub fn compute_deck_item_probability_from_db(
    database_path: &Path,
    deck_id: &str,
    items: &[DeckItem],
    config: &AppConfig,
    prompt: &str,
) -> Result<f64> {
    let probs = compute_deck_pool_probabilities_from_db(database_path, deck_id, items, config)?;
    Ok(probs.get(prompt).copied().unwrap_or(0.0))
}

#[derive(Debug, Clone)]
pub(crate) struct SymbolProbabilityInfo {
    pub projected_probability: f64,
    pub in_cooldown: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct SymbolMasteryRow {
    pub symbol: String,
    pub canonical_name: String,
    pub slots: Vec<Option<bool>>,
    pub recent_accuracy: Option<f64>,
    pub user_bias: f64,
    pub probability: SymbolProbabilityInfo,
}

pub(crate) fn build_deck_mastery_overview(
    database_path: &Path,
    deck_id: &str,
    items: &[DeckItem],
    config: &AppConfig,
) -> Result<Vec<SymbolMasteryRow>> {
    let limit = config.history_limit.clamp(1, 10_000);
    let snapshot = load_deck_scheduler_snapshot(
        database_path,
        deck_id,
        items,
        limit,
        effective_recent_exclusion(items.len(), config.recent_exclusion),
    )?;
    let now = current_unix_seconds();
    let rows: Vec<_> = items
        .iter()
        .map(|item| {
            let attempts = snapshot
                .attempts_by_symbol
                .get(&item.prompt)
                .map_or(&[][..], Vec::as_slice);
            let bias = config.clamp_user_bias(
                snapshot
                    .user_bias_by_symbol
                    .get(&item.prompt)
                    .copied()
                    .unwrap_or(0.0),
            );
            let raw = compute_symbol_raw_weight(attempts, bias, config, now);
            let cooldown = snapshot.recent_excluded_symbols.contains(&item.prompt);
            (item, attempts, bias, raw, cooldown)
        })
        .collect();
    let total: f64 = rows.iter().filter(|row| !row.4).map(|row| row.3).sum();
    if !total.is_finite() || total <= 0.0 {
        bail!("随机池权重无效，请检查训练倾向和出题权重配置。");
    }
    Ok(rows
        .into_iter()
        .map(|(item, attempts, bias, raw, cooldown)| {
            let accuracy = (!attempts.is_empty()).then(|| {
                attempts.iter().filter(|a| a.correct).count() as f64 / attempts.len() as f64
            });
            let mut slots: Vec<_> = attempts.iter().map(|a| Some(a.correct)).collect();
            slots.resize(limit, None);
            SymbolMasteryRow {
                symbol: item.prompt.clone(),
                canonical_name: item.canonical_name.clone(),
                slots,
                recent_accuracy: accuracy,
                user_bias: bias,
                probability: SymbolProbabilityInfo {
                    projected_probability: if cooldown && raw > 0.0 && raw.is_finite() {
                        1.0 / (1.0 + total / raw)
                    } else if cooldown {
                        0.0
                    } else {
                        raw / total
                    },
                    in_cooldown: cooldown,
                },
            }
        })
        .collect())
}

//! SQLite persistence for personal practice attempts, signed user tendency weights, and deck summaries.
//!
//! All functions store personal data exclusively in the SQLite database under `local/`
//! (or the path configured via `RuntimePaths`), keyed by `(deck_id, symbol)`.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use rusqlite::{params, Connection, OptionalExtension};

use crate::config::ensure_schema;
use crate::decks::{PracticeItem, DEFAULT_DECK_ID};
use crate::emotion_quiz::{EmotionGroupState, EmotionTrainingMode};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttemptRecord {
    pub correct: bool,
    pub timestamp: f64,
}

#[derive(Debug, Clone, Default)]
pub struct SchedulerSnapshot {
    pub attempts_by_symbol: HashMap<String, Vec<AttemptRecord>>,
    pub user_bias_by_symbol: HashMap<String, f64>,
    pub recent_excluded_symbols: HashSet<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeckPersonalStats {
    pub total_attempts: usize,
    pub practiced_items: usize,
    pub mastery_score: i32,
}

fn open_db(database_path: &Path) -> Result<Connection> {
    if let Some(parent) = database_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("无法创建数据库目录：{}", parent.display()))?;
        }
    }
    let conn = Connection::open(database_path)
        .with_context(|| format!("无法连接数据库：{}", database_path.display()))?;
    conn.busy_timeout(Duration::from_secs(5))?;
    ensure_schema(&conn)?;
    Ok(conn)
}

pub fn current_unix_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Returns the mastery score displayed on the Anki-style Home screen for a deck.
/// Currently fixed to `0` per product specification while keeping the clean extension point.
pub fn compute_deck_mastery_score(_database_path: &Path, _deck_id: &str) -> i32 {
    0
}

pub fn load_deck_personal_stats(database_path: &Path, deck_id: &str) -> Result<DeckPersonalStats> {
    let conn = open_db(database_path)?;
    let (total_attempts, practiced_items): (i64, i64) = conn.query_row(
        "SELECT COUNT(*), COUNT(DISTINCT symbol) FROM attempts WHERE deck_id = ?1",
        params![deck_id],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    Ok(DeckPersonalStats {
        total_attempts: total_attempts.max(0) as usize,
        practiced_items: practiced_items.max(0) as usize,
        mastery_score: compute_deck_mastery_score(database_path, deck_id),
    })
}

pub fn get_recent_attempts_for_deck(
    database_path: &Path,
    deck_id: &str,
    symbol: &str,
    limit: usize,
) -> Result<Vec<AttemptRecord>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let conn = open_db(database_path)?;
    let mut stmt = conn.prepare(
        "SELECT correct, ts FROM attempts
         WHERE deck_id = ?1 AND symbol = ?2
         ORDER BY ts DESC, id DESC
         LIMIT ?3",
    )?;
    let rows = stmt.query_map(params![deck_id, symbol, limit as i64], |row| {
        let correct_int: i64 = row.get(0)?;
        let ts: Option<f64> = row.get(1)?;
        Ok(AttemptRecord {
            correct: correct_int != 0,
            timestamp: ts.filter(|v| v.is_finite()).unwrap_or(0.0),
        })
    })?;

    let mut out = Vec::new();
    for item in rows {
        out.push(item?);
    }
    Ok(out)
}

pub fn get_recent_attempts(
    database_path: &Path,
    symbol: &str,
    limit: usize,
) -> Result<Vec<AttemptRecord>> {
    get_recent_attempts_for_deck(database_path, DEFAULT_DECK_ID, symbol, limit)
}

pub fn get_recent_symbols_for_deck(
    database_path: &Path,
    deck_id: &str,
    limit: usize,
) -> Result<Vec<String>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let conn = open_db(database_path)?;
    let mut stmt = conn.prepare(
        "SELECT symbol FROM attempts WHERE deck_id = ?1 ORDER BY ts DESC, id DESC LIMIT ?2",
    )?;
    let rows = stmt.query_map(params![deck_id, limit as i64], |row| {
        row.get::<_, String>(0)
    })?;

    let mut out = Vec::new();
    for item in rows {
        out.push(item?);
    }
    Ok(out)
}

pub fn get_recent_symbols(database_path: &Path, limit: usize) -> Result<Vec<String>> {
    get_recent_symbols_for_deck(database_path, DEFAULT_DECK_ID, limit)
}

pub fn record_attempt_for_deck(
    database_path: &Path,
    deck_id: &str,
    symbol: &str,
    answer: &str,
    correct: bool,
) -> Result<()> {
    record_attempt_for_deck_at(
        database_path,
        deck_id,
        symbol,
        answer,
        correct,
        current_unix_seconds(),
    )
}

pub fn record_attempt_for_deck_at(
    database_path: &Path,
    deck_id: &str,
    symbol: &str,
    answer: &str,
    correct: bool,
    timestamp: f64,
) -> Result<()> {
    if !timestamp.is_finite() {
        bail!("练习记录时间戳必须是有限浮点数：{timestamp}");
    }
    let conn = open_db(database_path)?;
    conn.execute(
        "INSERT INTO attempts(deck_id, symbol, answer, correct, ts) VALUES (?1, ?2, ?3, ?4, ?5)",
        params![deck_id, symbol, answer, i64::from(correct), timestamp],
    )
    .context("写入练习记录失败")?;
    Ok(())
}

/// Atomically records per-symbol outcomes for a multi-symbol question inside a single SQLite transaction.
pub fn record_attempts_batch_for_deck(
    database_path: &Path,
    deck_id: &str,
    answer: &str,
    outcomes: &[(String, bool)],
) -> Result<()> {
    record_attempts_batch_for_deck_at(
        database_path,
        deck_id,
        answer,
        outcomes,
        current_unix_seconds(),
    )
}

pub fn record_attempts_batch_for_deck_at(
    database_path: &Path,
    deck_id: &str,
    answer: &str,
    outcomes: &[(String, bool)],
    timestamp: f64,
) -> Result<()> {
    if !timestamp.is_finite() {
        bail!("练习记录时间戳必须是有限浮点数：{timestamp}");
    }
    if outcomes.is_empty() {
        return Ok(());
    }
    let mut conn = open_db(database_path)?;
    let tx = conn.transaction()?;
    {
        let mut stmt = tx.prepare_cached(
            "INSERT INTO attempts(deck_id, symbol, answer, correct, ts) VALUES (?1, ?2, ?3, ?4, ?5)",
        )?;
        for (sym, correct) in outcomes {
            stmt.execute(params![
                deck_id,
                sym,
                answer,
                i64::from(*correct),
                timestamp
            ])
            .with_context(|| format!("写入符号 `{sym}` 的练习记录失败"))?;
        }
    }
    tx.commit().context("提交批量练习记录事务失败")?;
    Ok(())
}

pub fn record_attempt(
    database_path: &Path,
    symbol: &str,
    answer: &str,
    correct: bool,
) -> Result<()> {
    record_attempt_for_deck(database_path, DEFAULT_DECK_ID, symbol, answer, correct)
}

pub fn record_attempt_at(
    database_path: &Path,
    symbol: &str,
    answer: &str,
    correct: bool,
    timestamp: f64,
) -> Result<()> {
    record_attempt_for_deck_at(
        database_path,
        DEFAULT_DECK_ID,
        symbol,
        answer,
        correct,
        timestamp,
    )
}

pub fn get_user_bias_for_deck(database_path: &Path, deck_id: &str, symbol: &str) -> Result<f64> {
    let conn = open_db(database_path)?;
    let value: Option<Option<f64>> = conn
        .query_row(
            "SELECT value FROM user_bias WHERE deck_id = ?1 AND symbol = ?2",
            params![deck_id, symbol],
            |row| row.get(0),
        )
        .optional()?;
    Ok(value.flatten().filter(|v| v.is_finite()).unwrap_or(0.0))
}

pub fn get_user_bias(database_path: &Path, symbol: &str) -> Result<f64> {
    get_user_bias_for_deck(database_path, DEFAULT_DECK_ID, symbol)
}

pub fn set_user_bias_for_deck(
    database_path: &Path,
    deck_id: &str,
    symbol: &str,
    value: f64,
) -> Result<()> {
    if !value.is_finite() {
        bail!("用户倾向权重必须是有限浮点数：{value}");
    }
    let conn = open_db(database_path)?;
    conn.execute(
        "INSERT INTO user_bias(deck_id, symbol, value) VALUES (?1, ?2, ?3)
         ON CONFLICT(deck_id, symbol) DO UPDATE SET value = excluded.value",
        params![deck_id, symbol, value],
    )
    .context("保存用户倾向权重失败")?;
    Ok(())
}

pub fn set_user_bias(database_path: &Path, symbol: &str, value: f64) -> Result<()> {
    set_user_bias_for_deck(database_path, DEFAULT_DECK_ID, symbol, value)
}

pub fn load_deck_scheduler_snapshot<T: PracticeItem>(
    database_path: &Path,
    deck_id: &str,
    catalog: &[T],
    history_limit: usize,
    recent_exclusion: usize,
) -> Result<SchedulerSnapshot> {
    let mut conn = open_db(database_path)?;
    let tx = conn.transaction()?;

    let mut attempts_by_symbol = HashMap::with_capacity(catalog.len());
    if history_limit > 0 {
        // The deck/symbol/time index lets SQLite stop at LIMIT for each item.
        // A window function over attempts would scan the entire history on every refresh.
        let mut stmt = tx.prepare_cached(
            "SELECT correct, ts FROM attempts
             WHERE deck_id = ?1 AND symbol = ?2
             ORDER BY ts DESC, id DESC
             LIMIT ?3",
        )?;
        for entry in catalog {
            let key = entry.item_key();
            let rows = stmt.query_map(params![deck_id, key, history_limit as i64], |row| {
                let correct_int: i64 = row.get(0)?;
                let ts: Option<f64> = row.get(1)?;
                Ok(AttemptRecord {
                    correct: correct_int != 0,
                    timestamp: ts.filter(|v| v.is_finite()).unwrap_or(0.0),
                })
            })?;
            let mut records = Vec::new();
            for item in rows {
                records.push(item?);
            }
            if !records.is_empty() {
                attempts_by_symbol.insert(key.to_string(), records);
            }
        }
    }

    let mut user_bias_by_symbol = HashMap::new();
    {
        let mut stmt =
            tx.prepare_cached("SELECT symbol, value FROM user_bias WHERE deck_id = ?1")?;
        let rows = stmt.query_map(params![deck_id], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, Option<f64>>(1)?))
        })?;
        for item in rows {
            let (sym, val) = item?;
            if let Some(v) = val.filter(|v| v.is_finite()) {
                user_bias_by_symbol.insert(sym, v);
            }
        }
    }

    let mut recent_excluded_symbols = HashSet::new();
    let active_keys: HashSet<&str> = catalog.iter().map(PracticeItem::item_key).collect();
    let max_exclude = recent_exclusion.min(active_keys.len().saturating_sub(1));
    if max_exclude > 0 {
        let scan_limit = (max_exclude * 12).max(64) as i64;
        let mut stmt = tx.prepare_cached(
            "SELECT symbol FROM attempts WHERE deck_id = ?1 ORDER BY ts DESC, id DESC LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![deck_id, scan_limit], |row| row.get::<_, String>(0))?;
        for item in rows {
            let sym = item?;
            if active_keys.contains(sym.as_str()) {
                recent_excluded_symbols.insert(sym);
                if recent_excluded_symbols.len() >= max_exclude {
                    break;
                }
            }
        }
    }

    tx.commit()?;
    Ok(SchedulerSnapshot {
        attempts_by_symbol,
        user_bias_by_symbol,
        recent_excluded_symbols,
    })
}

/// Loads all stored `user_bias` overrides for `deck_id`.
pub fn load_all_user_biases_for_deck(
    database_path: &Path,
    deck_id: &str,
) -> Result<HashMap<String, f64>> {
    let conn = open_db(database_path)?;
    let mut stmt = conn.prepare_cached("SELECT symbol, value FROM user_bias WHERE deck_id = ?1")?;
    let rows = stmt.query_map(params![deck_id], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, Option<f64>>(1)?))
    })?;
    let mut out = HashMap::new();
    for item in rows {
        let (sym, val) = item?;
        if let Some(v) = val.filter(|v| v.is_finite()) {
            out.insert(sym, v);
        }
    }
    Ok(out)
}

/// Removes every practice attempt, user tendency, and selection state for `deck_id`.
pub fn delete_deck_data(database_path: &Path, deck_id: &str) -> Result<()> {
    let mut conn = open_db(database_path)?;
    let tx = conn.transaction()?;
    tx.execute("DELETE FROM attempts WHERE deck_id = ?1", params![deck_id])?;
    tx.execute("DELETE FROM user_bias WHERE deck_id = ?1", params![deck_id])?;
    tx.execute(
        "DELETE FROM deck_item_selection WHERE deck_id = ?1",
        params![deck_id],
    )?;
    tx.execute(
        "DELETE FROM emotion_group_state WHERE deck_id = ?1",
        params![deck_id],
    )?;
    tx.commit().context("删除练习记录失败")?;
    Ok(())
}

pub fn load_emotion_group_state(
    database_path: &Path,
    deck_id: &str,
) -> Result<Option<EmotionGroupState>> {
    let conn = open_db(database_path)?;
    let row = conn
        .query_row(
            "SELECT mode, group_size, groups, current_group
             FROM emotion_group_state WHERE deck_id = ?1",
            params![deck_id],
            |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, i64>(3)?,
                ))
            },
        )
        .optional()?;
    let Some((mode, group_size, groups, current_group)) = row else {
        return Ok(None);
    };
    let groups: Vec<Vec<String>> = serde_json::from_str(&groups).unwrap_or_default();
    Ok(Some(EmotionGroupState {
        mode: EmotionTrainingMode::from_db(&mode),
        group_size: usize::try_from(group_size).unwrap_or(20).max(1),
        groups,
        current_group: usize::try_from(current_group).unwrap_or(0),
    }))
}

pub fn save_emotion_group_state(
    database_path: &Path,
    deck_id: &str,
    state: &EmotionGroupState,
) -> Result<()> {
    let conn = open_db(database_path)?;
    let groups = serde_json::to_string(&state.groups)?;
    conn.execute(
        "INSERT INTO emotion_group_state(deck_id, mode, group_size, groups, current_group)
         VALUES (?1, ?2, ?3, ?4, ?5)
         ON CONFLICT(deck_id) DO UPDATE SET
             mode = excluded.mode,
             group_size = excluded.group_size,
             groups = excluded.groups,
             current_group = excluded.current_group",
        params![
            deck_id,
            state.mode.as_str(),
            i64::try_from(state.group_size).unwrap_or(20),
            groups,
            i64::try_from(state.current_group).unwrap_or(0)
        ],
    )
    .context("保存情绪词分组失败")?;
    Ok(())
}

/// Loads stored symbol selection map (`symbol -> selected`) for `deck_id`.
/// Returns an empty map if the user has not customized selection for this deck yet.
pub fn load_deck_selection_map(
    database_path: &Path,
    deck_id: &str,
) -> Result<HashMap<String, bool>> {
    let conn = open_db(database_path)?;
    let mut stmt =
        conn.prepare_cached("SELECT symbol, selected FROM deck_item_selection WHERE deck_id = ?1")?;
    let rows = stmt.query_map(params![deck_id], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
    })?;
    let mut out = HashMap::new();
    for item in rows {
        let (sym, sel) = item?;
        out.insert(sym, sel != 0);
    }
    Ok(out)
}

/// Atomically persists the selection state for all catalog symbols of `deck_id`.
pub fn save_deck_selection_set<T: PracticeItem>(
    database_path: &Path,
    deck_id: &str,
    catalog: &[T],
    selected_keys: &HashSet<String>,
) -> Result<()> {
    let mut conn = open_db(database_path)?;
    let tx = conn.transaction()?;
    {
        let mut stmt = tx.prepare_cached(
            "INSERT INTO deck_item_selection(deck_id, symbol, selected) VALUES (?1, ?2, ?3)
             ON CONFLICT(deck_id, symbol) DO UPDATE SET selected = excluded.selected",
        )?;
        for entry in catalog {
            let key = entry.item_key();
            let is_sel = selected_keys.contains(key);
            stmt.execute(params![deck_id, key, i64::from(is_sel)])?;
        }
    }
    tx.commit().context("保存符号勾选状态失败")?;
    Ok(())
}

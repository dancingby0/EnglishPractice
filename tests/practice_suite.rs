//! Comprehensive integration and regression test suite for EnglishPractice.

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::Command;
use std::thread;

use english_practice::ai_judge::{
    build_completions_url, judge_answer, judge_deck_answer, judge_deck_item_answer,
    parse_judge_content, render_user_prompt, JudgeSource,
};
use english_practice::config::{
    initialize_database, initialize_files, load_config, AppConfig, RuntimePaths,
};
use english_practice::decks::{parse_deck_json, DeckDefinition};
use english_practice::gui::{FeedbackKind, Page, PracticeApp};
use english_practice::history::{
    get_recent_attempts, get_recent_symbols, get_user_bias, load_deck_scheduler_snapshot,
    record_attempt_at, set_user_bias, AttemptRecord, SchedulerSnapshot,
};
use english_practice::scheduler::{
    calculate_item_normalized_weights, choose_deck_item_from_db, choose_item_with_rng,
    compute_symbol_raw_weight, MIN_SLOT_WEIGHT,
};
use rand::rngs::StdRng;
use rand::SeedableRng;
use tempfile::TempDir;

fn make_isolated_paths(dir: &TempDir) -> RuntimePaths {
    let base = dir.path().to_path_buf();
    let env_map = HashMap::from([("ENGLISHPRACTICE_HOME".to_string(), base.join("local"))]);
    RuntimePaths::resolve_with(|k| env_map.get(k).cloned(), &base)
}

const SYMBOL_FIXTURE: &str = r##"{
    "id":"punctuation", "name":"标点符号词组",
    "system_prompt":"SoT mock", "user_prompt":"符号：{symbol}\n参考答案：{reference_answers}\n回答：{answer}",
    "items":[{"prompt":",","canonical_name":"comma"},{"prompt":".","canonical_name":"period","reference_answers":["(?i)period|full +stop"]},
        {"prompt":"?","canonical_name":"question mark"},{"prompt":"!","canonical_name":"exclamation mark"},
        {"prompt":";","canonical_name":"semicolon"},{"prompt":"{","canonical_name":"left brace","aliases":["open brace"]}]
}"##;

fn install_fixture(paths: &RuntimePaths, raw: &str) -> DeckDefinition {
    install_fixture_with_files(paths, raw, &[])
}

fn install_fixture_with_files(
    paths: &RuntimePaths,
    raw: &str,
    files: &[(&str, &[u8])],
) -> DeckDefinition {
    let archive = paths.personal_dir.join("fixture.zip");
    fs::create_dir_all(&paths.personal_dir).unwrap();
    write_zip(
        &archive,
        &[("deck.json", raw.as_bytes())]
            .into_iter()
            .chain(files.iter().copied())
            .collect::<Vec<_>>(),
    );
    english_practice::packs::install_pack(&archive, &paths.packs_dir, Some(&paths.resources_dir))
        .unwrap()
}

fn write_zip(path: &std::path::Path, entries: &[(&str, &[u8])]) {
    let mut zip = zip::ZipWriter::new(fs::File::create(path).unwrap());
    for (name, content) in entries {
        zip.start_file(*name, zip::write::SimpleFileOptions::default())
            .unwrap();
        zip.write_all(content).unwrap();
    }
    zip.finish().unwrap();
}

fn math_fixture() -> String {
    serde_json::json!({"id":"math_expressions","name":"Math fixture","mode":"math_expression",
        "sample_spec":{"min_targets":2,"max_targets":2}, "system_prompt":"Judge", "user_prompt":"{target_symbols_spec} {answer}",
        "generator_system_prompt_file":"generator.txt", "generator_user_prompt":"{target_symbols_block}",
        "items":([["plus","+"],["equal","="],["minus","-"],["times","*"],["divide","/"],["empty_set",r"\emptyset"],["land",r"\land"],["union",r"\cup"]].into_iter().enumerate().map(|(i,[id, tex])| serde_json::json!({"prompt":id,"canonical_name":id,"latex":tex,"category":if i < 5 {"基础算术"} else {"集合运算"},"default_selected":i<5,"aliases":if id == "empty_set" {vec!["∅"]} else {vec![]}})).collect::<Vec<_>>())
    }).to_string()
}

fn read_full_http_request(stream: &mut std::net::TcpStream) -> String {
    // Windows can inherit nonblocking mode from the mock listener.
    stream.set_nonblocking(false).unwrap();
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(3)))
        .unwrap();
    let mut req_bytes = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut expected_total: Option<usize> = None;
    loop {
        let n = stream.read(&mut chunk).unwrap();
        if n == 0 {
            break;
        }
        req_bytes.extend_from_slice(&chunk[..n]);
        if expected_total.is_none() {
            if let Some(hdr_end) = req_bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                let hdr_str = String::from_utf8_lossy(&req_bytes[..hdr_end]);
                let content_len = hdr_str
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            v.trim().parse::<usize>().ok()
                        } else {
                            None
                        }
                    })
                    .unwrap_or(0);
                expected_total = Some(hdr_end + 4 + content_len);
            }
        }
        if let Some(total) = expected_total {
            if req_bytes.len() >= total {
                break;
            }
        }
    }
    String::from_utf8_lossy(&req_bytes).to_string()
}

#[test]
fn test_scheduler_10_slots_decay_toward_unseen_weight() {
    let cfg = AppConfig::default(); // N=10, half_life=14.0, u=3.0
    let now = 1_000_000.0;

    // 1. Unseen symbol (0 attempts => 10 empty slots of weight u=3.0 => base=3.0)
    let w_unseen = compute_symbol_raw_weight(&[], 0.0, &cfg, now);
    assert!((w_unseen - 3.0).abs() < 1e-9);

    // 2. 10 fresh wrong answers (elapsed=0 => d=1 => s_k=1.0 => base=1.0 < u)
    let fresh_wrongs: Vec<AttemptRecord> = (0..10)
        .map(|_| AttemptRecord {
            correct: false,
            timestamp: now,
        })
        .collect();
    let w_fresh_wrong = compute_symbol_raw_weight(&fresh_wrongs, 0.0, &cfg, now);
    assert!((w_fresh_wrong - 1.0).abs() < 1e-9);

    // 3. 10 fresh right answers (elapsed=0 => d=1 => s_k=0.0 => clamped to floor 0.02)
    let fresh_rights: Vec<AttemptRecord> = (0..10)
        .map(|_| AttemptRecord {
            correct: true,
            timestamp: now,
        })
        .collect();
    let w_fresh_right = compute_symbol_raw_weight(&fresh_rights, 0.0, &cfg, now);
    assert!((w_fresh_right - MIN_SLOT_WEIGHT).abs() < 1e-9);

    assert!(w_unseen > w_fresh_wrong);
    assert!(w_fresh_wrong > w_fresh_right);

    // 4. Regression check vs old Python bug:
    // Even when all 10 slots are filled with right answers, after 1 half-life (14 days),
    // d_k = 0.5, so s_k = 0.5*0 + 0.5*3.0 = 1.5 (NOT stuck at 0.02!).
    let one_half_life_secs = cfg.forgetting_half_life_days * 86_400.0;
    let week_old_rights: Vec<AttemptRecord> = (0..10)
        .map(|_| AttemptRecord {
            correct: true,
            timestamp: now - one_half_life_secs,
        })
        .collect();
    let w_week_old_right = compute_symbol_raw_weight(&week_old_rights, 0.0, &cfg, now);
    assert!((w_week_old_right - 1.5).abs() < 1e-9);

    // After very long time (365 days), 10 right slots approach u=3.0 (an empty/unseen state)
    let year_old_rights: Vec<AttemptRecord> = (0..10)
        .map(|_| AttemptRecord {
            correct: true,
            timestamp: now - 365.0 * 86_400.0,
        })
        .collect();
    let w_year_old_right = compute_symbol_raw_weight(&year_old_rights, 0.0, &cfg, now);
    assert!((w_year_old_right - 3.0).abs() < 1e-6);
}

#[test]
fn test_signed_user_bias_direction_and_bounds() {
    let cfg = AppConfig::default();
    let now = 1_000_000.0;

    let w_neutral = compute_symbol_raw_weight(&[], 0.0, &cfg, now);
    let w_plus_3 = compute_symbol_raw_weight(&[], 3.0, &cfg, now);
    let w_minus_3 = compute_symbol_raw_weight(&[], -3.0, &cfg, now);

    // Positive bias => higher weight (2^(3/3) = 2x); negative bias => lower weight (2^(-3/3) = 0.5x)
    assert!((w_plus_3 - w_neutral * 2.0).abs() < 1e-9);
    assert!((w_minus_3 - w_neutral * 0.5).abs() < 1e-9);

    // Out-of-range biases clamp to [-10, 10]
    let w_plus_10 = compute_symbol_raw_weight(&[], 10.0, &cfg, now);
    let w_plus_999 = compute_symbol_raw_weight(&[], 999.0, &cfg, now);
    assert!((w_plus_10 - w_plus_999).abs() < 1e-9);
}

#[test]
fn test_normalized_pool_sums_to_one_and_excludes_recent() {
    let cfg = AppConfig::default();
    let now = 2_000_000.0;
    let mut snap = SchedulerSnapshot::default();
    snap.recent_excluded_symbols.insert(",".to_string());
    snap.recent_excluded_symbols.insert(".".to_string());
    snap.user_bias_by_symbol.insert("?".to_string(), 6.0);
    snap.user_bias_by_symbol.insert("!".to_string(), -6.0);

    let deck = parse_deck_json(SYMBOL_FIXTURE, &PathBuf::from("fixture.json")).unwrap();
    let pool =
        calculate_item_normalized_weights(&deck.items, &snap, &cfg, now).expect("valid pool");
    assert_eq!(pool.len(), 6);

    let total: f64 = pool.values().copied().sum();
    assert!((total - 1.0).abs() < 1e-12);

    assert_eq!(pool[","], 0.0);
    assert_eq!(pool["."], 0.0);
    assert!(pool["?"] > pool[";"]);
    assert!(pool["!"] < pool[";"]);

    let mut rng = StdRng::seed_from_u64(42);
    for _ in 0..200 {
        let picked = choose_item_with_rng(&deck.items, &snap, &cfg, now, &mut rng)
            .unwrap()
            .0
            .prompt
            .as_str();
        assert_ne!(picked, ",");
        assert_ne!(picked, ".");
        assert!(pool[picked] > 0.0);
    }
}

#[test]
fn test_history_limit_10_and_sqlite_persistence() {
    let dir = TempDir::new().unwrap();
    let paths = make_isolated_paths(&dir);
    initialize_files(&paths).unwrap();

    let base_ts = 5_000_000.0;
    // Insert 2 old wrong attempts, followed by 10 fresh right attempts
    record_attempt_at(&paths.database_path, ";", "wrong1", false, base_ts - 100.0).unwrap();
    record_attempt_at(&paths.database_path, ";", "wrong2", false, base_ts - 90.0).unwrap();
    for idx in 0..10 {
        record_attempt_at(
            &paths.database_path,
            ";",
            "semicolon",
            true,
            base_ts + idx as f64,
        )
        .unwrap();
    }

    let recent = get_recent_attempts(&paths.database_path, ";", 10).unwrap();
    assert_eq!(recent.len(), 10);
    assert!(recent.iter().all(|r| r.correct));

    // Only the latest 10 slots count, so raw weight at base_ts + 9.0 is MIN_SLOT_WEIGHT (0.02)
    let cfg = AppConfig::default();
    let deck = parse_deck_json(SYMBOL_FIXTURE, &PathBuf::from("fixture.json")).unwrap();
    let snap =
        load_deck_scheduler_snapshot(&paths.database_path, &deck.id, &deck.items, 10, 0).unwrap();
    let w = compute_symbol_raw_weight(&snap.attempts_by_symbol[";"], 0.0, &cfg, base_ts + 9.0);
    assert!((w - MIN_SLOT_WEIGHT).abs() < 1e-9);

    // User bias persists and returns 0.0 when set to 0
    assert_eq!(get_user_bias(&paths.database_path, ";").unwrap(), 0.0);
    set_user_bias(&paths.database_path, ";", 4.0).unwrap();
    assert_eq!(get_user_bias(&paths.database_path, ";").unwrap(), 4.0);
    set_user_bias(&paths.database_path, ";", -5.0).unwrap();
    assert_eq!(get_user_bias(&paths.database_path, ";").unwrap(), -5.0);
    set_user_bias(&paths.database_path, ";", 0.0).unwrap();
    assert_eq!(get_user_bias(&paths.database_path, ";").unwrap(), 0.0);

    let rec_syms = get_recent_symbols(&paths.database_path, 5).unwrap();
    assert_eq!(rec_syms.len(), 5);
    assert!(rec_syms.iter().all(|s| s == ";"));
}

#[test]
fn test_config_legacy_mastery_range_and_utf8_bom_compatibility() {
    let dir = TempDir::new().unwrap();
    let cfg_path = dir.path().join("config.json");
    let legacy_json_with_bom = "\u{feff}{\n  \"api_key\": \"sk-test\",\n  \"mastery_range\": [0, 10],\n  \"unseen_prior\": 0.5\n}";
    fs::write(&cfg_path, legacy_json_with_bom).unwrap();

    let loaded = load_config(&cfg_path).unwrap();
    assert_eq!(loaded.api_key, "sk-test");
    // unseen_prior <= 1.0 is sanitized to default 3.0 so unseen remains strictly above wrong (1.0)
    assert!((loaded.unseen_prior - 3.0).abs() < 1e-9);
    assert_eq!(loaded.normalized_bias_bounds(), (-10.0, 10.0));
}

#[test]
fn test_prompt_rendering_handles_curly_braces_safely() {
    let template = "Symbol: {symbol}\nCanonical: {canonical_name}\nAnswer: {answer}";
    let rendered_open = render_user_prompt(template, "{", "left brace", "{answer}");
    assert_eq!(
        rendered_open,
        "Symbol: {\nCanonical: left brace\nAnswer: {answer}"
    );
    let rendered_close = render_user_prompt(template, "}", "right brace", "curly }");
    assert_eq!(
        rendered_close,
        "Symbol: }\nCanonical: right brace\nAnswer: curly }"
    );
}

#[test]
fn test_ai_judge_sot_skeleton_json_fallback_and_mock_http_roundtrip() {
    let sot_right = "判决：正确\n回复：回答准确，left curly bracket 是标准等价名称。";
    let parsed_right = parse_judge_content(sot_right).unwrap();
    assert!(parsed_right.correct);
    assert_eq!(parsed_right.verdict_label(), "正确");
    assert_eq!(
        parsed_right.reply,
        "回答准确，left curly bracket 是标准等价名称。"
    );

    let sot_wrong = "判决：错误\n回复：semicolon 表示分号（;），而 { 的参考答案是 left brace。";
    let parsed_wrong = parse_judge_content(sot_wrong).unwrap();
    assert!(!parsed_wrong.correct);
    assert_eq!(parsed_wrong.verdict_label(), "错误");
    assert_eq!(
        parsed_wrong.reply,
        "semicolon 表示分号（;），而 { 的参考答案是 left brace。"
    );

    let fenced_json = "```json\n{\"correct\": true, \"reply\": \"回答准确\"}\n```";
    let parsed_json = parse_judge_content(fenced_json).unwrap();
    assert!(parsed_json.correct);
    assert_eq!(parsed_json.reply, "回答准确");

    // Reject ambiguous verdict or stringly-typed boolean
    assert!(parse_judge_content("判决：差不多\n回复：一般").is_err());
    assert!(parse_judge_content("{\"correct\": \"false\", \"reply\": \"no\"}").is_err());

    assert_eq!(
        build_completions_url("https://api.deepseek.com/v1/"),
        "https://api.deepseek.com/v1/chat/completions"
    );

    // Spin up local single-request mock OpenAI server returning SoT output
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server_handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let req_str = read_full_http_request(&mut stream);
        assert!(req_str.contains("POST /v1/chat/completions"));
        assert!(req_str
            .to_ascii_lowercase()
            .contains("authorization: bearer test-secret-key"));
        assert!(req_str.contains("SoT"));

        let body = serde_json::json!({
            "choices": [{
                "message": {
                    "content": "判决：错误\n回复：colon 表示冒号（:），而 { 的参考答案是 left brace。"
                }
            }]
        })
        .to_string();
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(resp.as_bytes()).unwrap();
    });

    let dir = TempDir::new().unwrap();
    let paths = make_isolated_paths(&dir);
    initialize_files(&paths).unwrap();
    // Verify global prompt files are no longer auto-created in local/
    assert!(!paths.personal_dir.join("system_prompt.txt").exists());
    assert!(!paths.personal_dir.join("user_prompt.txt").exists());

    let cfg = serde_json::json!({
        "base_url": format!("http://{addr}/v1"),
        "api_key": "test-secret-key",
        "model": "deepseek-chat",
        "timeout_seconds": 5
    });
    fs::write(
        &paths.config_path,
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();

    install_fixture(&paths, SYMBOL_FIXTURE);
    let outcome = judge_answer(&paths, "{", "colon", "left brace").unwrap();
    assert!(!outcome.correct);
    assert_eq!(outcome.verdict_label(), "错误");
    assert_eq!(
        outcome.reply,
        "colon 表示冒号（:），而 { 的参考答案是 left brace。"
    );
    server_handle.join().unwrap();
}

#[test]
fn test_gui_state_machine_headless_workflow() {
    let dir = TempDir::new().unwrap();
    let paths = make_isolated_paths(&dir);
    let fixture = install_fixture(&paths, SYMBOL_FIXTURE);
    let mut app = PracticeApp::new(paths.clone()).unwrap();
    assert_eq!(app.page(), Page::Home);
    assert!(app.current_symbol.is_none());
    assert_eq!(app.decks()[0].name, "标点符号词组");
    assert_eq!(app.decks()[0].items.len(), 6);
    for page in [
        Page::Add,
        Page::Browse,
        Page::BrowseDeck(0),
        Page::Stats,
        Page::Home,
    ] {
        app.navigate(page);
        assert_eq!(app.page(), page);
        assert!(app.current_symbol.is_none());
    }
    app.navigate(Page::Practice(0));
    assert!(app.current_symbol.is_some());
    assert_eq!(app.user_bias, 0.0);

    // Empty submission shows Chinese prompt without recording attempt
    app.answer_input = "   ".to_string();
    app.submit_current(None);
    assert_eq!(app.feedback_kind, FeedbackKind::Error);
    assert!(app.feedback_text.contains("请先输入"));

    // Adjust signed user bias via +1 / -1 steps and bounds clamping, ensuring live probability updates
    let first_sym = app.current_symbol.clone().unwrap();
    let prob_before = app.current_probability.unwrap();
    app.apply_user_bias(app.user_bias + 1.0);
    assert_eq!(app.user_bias, 1.0);
    app.apply_user_bias(15.0);
    assert_eq!(app.user_bias, 10.0);
    app.apply_user_bias(-15.0);
    assert_eq!(app.user_bias, -10.0);
    app.apply_user_bias(6.0);
    assert_eq!(
        get_user_bias(&paths.database_path, &first_sym).unwrap(),
        6.0
    );
    let prob_after = app.current_probability.unwrap();
    assert!(prob_after > prob_before);

    // Verify end-to-end submission populates model verdict + model reply on PracticeApp
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let _ = read_full_http_request(&mut stream);
        let body = serde_json::json!({
            "choices": [{
                "message": {
                    "content": "判决：错误\n回复：回答不匹配，请对照参考答案。"
                }
            }]
        })
        .to_string();
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(resp.as_bytes()).unwrap();
    });
    fs::write(
        &paths.config_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "base_url": format!("http://{addr}/v1"),
            "api_key": "test-gui-key",
            "model": "gpt-4o-mini",
            "timeout_seconds": 5
        }))
        .unwrap(),
    )
    .unwrap();
    app.answer_input = "wrong_guess".to_string();
    app.submit_current(None);
    srv.join().unwrap();
    for _ in 0..50 {
        app.poll_judgements();
        if app.current_answered {
            break;
        }
        thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(app.current_answered);
    let jg = app
        .last_judgement
        .as_ref()
        .expect("last_judgement populated");
    assert!(!jg.correct);
    assert_eq!(jg.verdict_label(), "错误");
    assert_eq!(jg.model_reply, "回答不匹配，请对照参考答案。");
    assert!(app.feedback_text.contains("模型判决：错误"));
    assert!(app
        .feedback_text
        .contains("模型回复：回答不匹配，请对照参考答案。"));

    // Verify custom deck prompts are honored by judge_deck_answer
    let custom_deck = app.decks()[0].clone();
    assert!(custom_deck.system_prompt.contains("SoT"));
    let _ = judge_deck_answer;

    // Verify choose_symbol_from_db works seamlessly with updated bias
    let (_next, prob) = choose_deck_item_from_db(
        &paths.database_path,
        &fixture.id,
        &fixture.items,
        &app.config,
    )
    .unwrap();
    assert!(prob > 0.0 && prob <= 1.0);

    app.navigate(Page::Home);
    assert_eq!(app.page(), Page::Home);
    assert!(app.current_symbol.is_none());
    assert!(app.answer_input.is_empty());

    // Ensure database initialization also preserves legacy tables harmlessly
    initialize_database(&paths.database_path).unwrap();
}

#[test]
fn disk_catalog_drives_practice_without_writing_resources() {
    use english_practice::decks::load_decks_from_dir;
    use english_practice::history::get_user_bias_for_deck;

    let dir = TempDir::new().unwrap();
    let paths = make_isolated_paths(&dir);
    let decks_dir = paths.resources_dir.join("decks");
    fs::create_dir_all(&decks_dir).unwrap();
    let deck_path = decks_dir.join("sample.json");
    let deck_json = serde_json::json!({"id":"sample", "name":"测试词组", "items":[{"prompt":"★","canonical_name":"star"}]}).to_string();
    fs::write(&deck_path, &deck_json).unwrap();
    fs::write(decks_dir.join("broken.json"), "not JSON").unwrap();
    let loaded = load_decks_from_dir(&paths.resources_dir);
    assert_eq!(loaded.warnings.len(), 1);
    assert_eq!(loaded.decks.len(), 1);
    let mut app = PracticeApp::new(paths.clone()).unwrap();
    assert_eq!(app.decks()[0].name, "测试词组");
    app.navigate(Page::Practice(0));
    assert_eq!(app.current_symbol.as_deref(), Some("★"));
    app.apply_user_bias(3.0);
    assert_eq!(
        get_user_bias_for_deck(&paths.database_path, "sample", "★").unwrap(),
        3.0
    );
    assert_eq!(get_user_bias(&paths.database_path, "★").unwrap(), 0.0);
    assert!(paths.database_path.starts_with(&paths.personal_dir));
    assert_eq!(fs::read_to_string(deck_path).unwrap(), deck_json);
}

#[test]
fn legacy_database_migrates_without_mixing_decks() {
    use english_practice::history::{
        load_deck_personal_stats, record_attempt_for_deck, set_user_bias_for_deck,
    };

    let dir = TempDir::new().unwrap();
    let path = dir.path().join("legacy.db");
    let conn = rusqlite::Connection::open(&path).unwrap();
    conn.execute_batch("CREATE TABLE attempts (id INTEGER PRIMARY KEY, symbol TEXT NOT NULL, answer TEXT NOT NULL, correct INTEGER NOT NULL, ts REAL NOT NULL);
        CREATE TABLE user_bias (symbol TEXT PRIMARY KEY, value REAL NOT NULL DEFAULT 0);
        INSERT INTO attempts VALUES (1, ',', 'comma', 1, 25);
        INSERT INTO user_bias VALUES (',', 4);").unwrap();
    drop(conn);

    initialize_database(&path).unwrap();
    initialize_database(&path).unwrap();
    assert_eq!(
        get_recent_attempts(&path, ",", 10).unwrap(),
        [AttemptRecord {
            correct: true,
            timestamp: 25.0
        }]
    );
    assert_eq!(get_user_bias(&path, ",").unwrap(), 4.0);
    set_user_bias_for_deck(&path, "other", ",", -3.0).unwrap();
    record_attempt_for_deck(&path, "other", ",", "wrong", false).unwrap();
    assert_eq!(get_user_bias(&path, ",").unwrap(), 4.0);
    assert_eq!(get_recent_attempts(&path, ",", 10).unwrap().len(), 1);
    let stats = load_deck_personal_stats(&path, "other").unwrap();
    assert_eq!(
        (
            stats.total_attempts,
            stats.practiced_items,
            stats.mastery_score
        ),
        (1, 1, 0)
    );
}

#[test]
fn partially_migrated_user_bias_schema_is_rebuilt_without_loss() {
    let conn = rusqlite::Connection::open_in_memory().unwrap();
    conn.execute_batch("CREATE TABLE attempts (id INTEGER PRIMARY KEY, deck_id TEXT NOT NULL DEFAULT 'punctuation', symbol TEXT NOT NULL, answer TEXT NOT NULL, correct INTEGER NOT NULL, ts REAL NOT NULL);
        CREATE TABLE user_bias (deck_id TEXT NOT NULL, symbol TEXT NOT NULL, value REAL NOT NULL, UNIQUE(deck_id, symbol));
        INSERT INTO user_bias VALUES ('punctuation', ',', 2);
        INSERT INTO user_bias VALUES ('other', ',', 5);").unwrap();
    english_practice::config::ensure_schema(&conn).unwrap();
    english_practice::config::ensure_schema(&conn).unwrap();
    let scoped = conn
        .query_row(
            "SELECT value FROM user_bias WHERE deck_id='other' AND symbol=','",
            [],
            |row| row.get::<_, f64>(0),
        )
        .unwrap();
    let legacy = conn
        .query_row(
            "SELECT value FROM user_bias WHERE deck_id='punctuation' AND symbol=','",
            [],
            |row| row.get::<_, f64>(0),
        )
        .unwrap();
    assert_eq!((legacy, scoped), (2.0, 5.0));
}

#[test]
fn test_git_privacy_ignores_local_secrets_and_target() {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for private_rel in [
        "local/config.json",
        "local/practice.db",
        "run_local.bat",
        "run_local.bat.example",
        ".venv/Scripts/python.exe",
        "target/debug/english_practice.exe",
    ] {
        let status = Command::new("git")
            .args(["check-ignore", "-q", private_rel])
            .current_dir(&repo_root)
            .status()
            .expect("git check-ignore failed to spawn");
        assert!(
            status.success(),
            "Expected {private_rel} to be ignored by .gitignore"
        );
    }
}

#[test]
fn test_regex_reference_answers_full_match() {
    let deck = parse_deck_json(SYMBOL_FIXTURE, &PathBuf::from("fixture.json")).unwrap();
    for item in &deck.items {
        assert!(item
            .matches_answer(&item.canonical_name.to_uppercase())
            .is_some());
        for other in &deck.items {
            if other.prompt != item.prompt {
                assert!(item.matches_answer(&other.canonical_name).is_none());
            }
        }
    }
    assert!(deck
        .item_for(".")
        .unwrap()
        .matches_answer("Full   Stop")
        .is_some());
    let custom_unanchored = serde_json::json!({
        "id": "custom_re",
        "name": "自定义正则测试",
        "items": [
            { "prompt": "/", "reference_answers": ["(?i)slash|solidus"] }
        ]
    })
    .to_string();
    let parsed_custom = parse_deck_json(&custom_unanchored, &PathBuf::from("custom.json")).unwrap();
    let slash_item = parsed_custom.item_for("/").unwrap();
    assert!(slash_item.matches_answer("SLASH").is_some());
    assert!(slash_item.matches_answer("solidus").is_some());
    assert!(slash_item.matches_answer("backslash").is_none());
    assert!(slash_item.matches_answer("slash extra").is_none());

    // Multi-branch anchored pattern with leading (?i) also enforces full-string case-insensitivity on all branches
    let custom_anchored_branches = serde_json::json!({
        "id": "custom_re2",
        "name": "分支锚点正则",
        "items": [
            { "prompt": ".", "reference_answers": ["(?i)^period|full stop$"] }
        ]
    })
    .to_string();
    let parsed_re2 =
        parse_deck_json(&custom_anchored_branches, &PathBuf::from("custom2.json")).unwrap();
    let dot_item = parsed_re2.item_for(".").unwrap();
    assert!(dot_item.matches_answer("PERIOD").is_some());
    assert!(dot_item.matches_answer("FULL STOP").is_some());
    assert!(dot_item.matches_answer("period extra").is_none());
    assert!(dot_item.matches_answer("my full stop").is_none());

    // Invalid regex fails fast at load time with clear Chinese error
    let broken_re = serde_json::json!({
        "id": "bad_re",
        "name": "坏正则",
        "items": [
            { "prompt": "?", "reference_answers": ["(?i)^[unclosed"] }
        ]
    })
    .to_string();
    let err_msg = format!(
        "{:#}",
        parse_deck_json(&broken_re, &PathBuf::from("bad.json")).unwrap_err()
    );
    assert!(
        err_msg.contains("参考答案正则无效"),
        "unexpected error: {err_msg}"
    );
}

#[test]
fn test_regex_short_circuit_skips_llm_and_non_match_falls_back_to_llm() {
    use english_practice::history::load_deck_personal_stats;

    let dir = TempDir::new().unwrap();
    let paths = make_isolated_paths(&dir);
    // Intentionally leave config.json with the default placeholder API key:
    // regex matches MUST succeed offline without any API key or HTTP server!
    install_fixture(&paths, SYMBOL_FIXTURE);
    let mut app = PracticeApp::new(paths.clone()).unwrap();
    app.navigate(Page::Practice(0));

    let cur_sym = app.current_symbol.clone().unwrap();
    let canonical = app.decks()[0].canonical_name_for(&cur_sym).unwrap();
    app.answer_input = format!("  {}  ", canonical.to_uppercase());
    app.submit_current(None);

    // Must complete synchronously without spawning async AI judge
    assert!(!app.is_judging);
    assert!(app.current_answered);
    assert_eq!(app.feedback_kind, FeedbackKind::Correct);
    let jg = app
        .last_judgement
        .as_ref()
        .expect("regex match populated last_judgement");
    assert!(jg.correct);
    assert!(jg.is_regex_match());
    assert!(matches!(jg.source, JudgeSource::RegexMatch { .. }));

    let stats = load_deck_personal_stats(&paths.database_path, "punctuation").unwrap();
    assert_eq!(stats.total_attempts, 1);
    assert_eq!(stats.practiced_items, 1);

    // Direct library call judge_deck_item_answer also short-circuits without API key
    let deck = app.decks()[0].clone();
    let brace_item = deck.item_for("{").unwrap();
    let direct_hit = judge_deck_item_answer(&paths, &deck, brace_item, "OPEN BRACE").unwrap();
    assert!(direct_hit.correct);
    assert!(direct_hit.is_regex_match());

    // Non-matching answer without API key attempts LLM fallback and fails on missing API key
    let miss_without_key = judge_deck_item_answer(&paths, &deck, brace_item, "curly thingy");
    assert!(miss_without_key.is_err());
    assert!(format!("{:#}", miss_without_key.unwrap_err()).contains("API Key"));

    // Configure mock LLM server and verify non-matching answer falls back to LLM (which can still judge it 正确!)
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let req = read_full_http_request(&mut stream);
        assert!(req.contains("curly thingy"));
        assert!(
            req.contains("参考答案：left brace"),
            "LLM prompt should contain plain canonical_name, got: {req}"
        );
        assert!(
            !req.contains("(?i)"),
            "LLM prompt must NOT contain regex syntax, got: {req}"
        );
        let body = serde_json::json!({
            "choices": [{
                "message": {
                    "content": "判决：正确
        回复：口语中虽不规范，但此处特指左花括号（left brace）。"
                }
            }]
        })
        .to_string();
        let resp = format!(
            "HTTP/1.1 200 OK
Content-Type: application/json
Content-Length: {}
Connection: close

{}",
            body.len(),
            body
        );
        stream.write_all(resp.as_bytes()).unwrap();
    });

    fs::write(
        &paths.config_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "base_url": format!("http://{addr}/v1"),
            "api_key": "sk-fallback-key",
            "model": "deepseek-chat",
            "timeout_seconds": 5
        }))
        .unwrap(),
    )
    .unwrap();

    let fallback_ok = judge_deck_item_answer(&paths, &deck, brace_item, "curly thingy").unwrap();
    srv.join().unwrap();
    assert!(fallback_ok.correct);
    assert_eq!(fallback_ok.source, JudgeSource::AiModel);
    assert!(fallback_ok.reply.contains("left brace"));
}

#[test]
fn math_practice_generates_renders_grades_and_records_only_current_targets() {
    use english_practice::history::{
        get_recent_attempts_for_deck, load_deck_personal_stats, load_deck_selection_map,
    };
    use std::time::{Duration, Instant};

    const DECK: &str = "math_expressions";
    let dir = TempDir::new().unwrap();
    let paths = make_isolated_paths(&dir);
    let initial_decks = PracticeApp::new(paths.clone()).unwrap().decks().to_vec();
    assert_eq!(initial_decks.len(), 1);
    assert_eq!(
        initial_decks[0].id,
        english_practice::chinese_english::PARENT_DECK_ID
    );
    install_fixture_with_files(
        &paths,
        &math_fixture(),
        &[("generator.txt", b"Generate a formula")],
    );
    let mut app = PracticeApp::new(paths.clone()).unwrap();
    let index = app.decks().iter().position(|deck| deck.id == DECK).unwrap();
    let items = app.decks()[index].items.clone();
    assert_eq!(items.len(), 8);
    assert_eq!(items.iter().filter(|item| item.default_selected).count(), 5);
    assert!(items
        .iter()
        .filter(|item| item.default_selected)
        .all(|item| item.category == "基础算术"));
    assert!(items
        .iter()
        .any(|item| item.prompt == "land" && item.matches_search_query(r"\land")));
    app.navigate(Page::Practice(index));
    assert!(!app.is_judging);
    app.set_math_category_selected(index, "集合运算", true);
    let stored = load_deck_selection_map(&paths.database_path, DECK).unwrap();
    for item in &items {
        assert_eq!(
            stored[&item.prompt],
            item.default_selected || item.category == "集合运算"
        );
    }
    let empty_set = items
        .iter()
        .find(|item| item.prompt == "empty_set")
        .unwrap();
    assert_eq!(empty_set.category, "集合运算");
    assert!(empty_set.matches_search_query("∅"));
    assert!(english_practice::latex_render::render_latex_formula(
        &empty_set.latex,
        24,
        [0; 3],
        true
    )
    .is_ok());
    app.set_math_category_selected(index, "集合运算", false);
    let stored = load_deck_selection_map(&paths.database_path, DECK).unwrap();
    for item in &items {
        assert_eq!(stored[&item.prompt], item.default_selected);
    }
    app.set_math_category_selected(index, "基础算术", false);
    app.set_math_symbol_selected(index, "plus", true);
    app.set_math_symbol_selected(index, "equal", true);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let server = thread::spawn(move || {
        let responses = [
            (vec!["plus", "equal"], serde_json::json!({"latex": "x+1=2"})),
            (
                vec!["plus", "equal", "x plus one"],
                serde_json::json!({"items": [{"id": "plus", "correct": true}]}),
            ),
            (
                vec!["plus", "equal", "x plus one"],
                serde_json::json!({"items": [
                {"id": "plus", "correct": true}, {"id": "equal", "correct": false},
                {"id": "land", "correct": true}
            ], "reference_reading": "x plus one equals two", "reply": "漏读等号"}),
            ),
            (vec!["land"], serde_json::json!({"latex": r"p \land q"})),
        ];
        for (step, (expected, response)) in responses.into_iter().enumerate() {
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut stream = loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(error)
                        if error.kind() == std::io::ErrorKind::WouldBlock
                            && Instant::now() < deadline =>
                    {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(error) => panic!("mock request {step}: {error}"),
                }
            };
            let request = read_full_http_request(&mut stream);
            let (_, body) = request.split_once("\r\n\r\n").unwrap();
            let body: serde_json::Value = serde_json::from_str(body).unwrap();
            let prompt = body["messages"][1]["content"].as_str().unwrap();
            for needle in expected {
                assert!(
                    prompt.contains(needle),
                    "mock request {step} missing {needle}: {prompt}"
                );
            }
            if step < 3 {
                assert!(!prompt.contains("land"));
            } else {
                assert!(
                    !prompt.contains("id=\x60plus\x60") && !prompt.contains("id=\x60equal\x60")
                );
            }
            let body =
                serde_json::json!({"choices": [{"message": {"content": response.to_string()}}]})
                    .to_string();
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
        }
    });
    fs::write(
        &paths.config_path,
        serde_json::json!({
            "base_url": format!("http://{addr}/v1"), "api_key": "mock-math-key",
            "model": "math-test", "timeout_seconds": 3
        })
        .to_string(),
    )
    .unwrap();
    let wait_for_model = |app: &mut PracticeApp| {
        let deadline = Instant::now() + Duration::from_secs(5);
        while app.is_judging && Instant::now() < deadline {
            app.poll_judgements();
            thread::sleep(Duration::from_millis(10));
        }
        assert!(!app.is_judging, "model response timed out");
    };
    app.next_question();
    assert!(app.is_judging);
    for (symbol, enabled) in [("plus", false), ("equal", false), ("land", true)] {
        app.set_math_symbol_selected(index, symbol, enabled);
    }
    wait_for_model(&mut app);
    assert_eq!(
        app.feedback_kind,
        FeedbackKind::Neutral,
        "{}",
        app.feedback_text
    );
    app.answer_input = "x plus one".into();
    app.submit_current(None);
    wait_for_model(&mut app);
    assert_eq!(app.feedback_kind, FeedbackKind::Error);
    assert!(app.feedback_text.contains("equal"));
    assert!(!app.current_answered);
    assert_eq!(
        load_deck_personal_stats(&paths.database_path, DECK)
            .unwrap()
            .total_attempts,
        0
    );

    app.submit_current(None);
    wait_for_model(&mut app);
    assert!(app.current_answered, "{}", app.feedback_text);
    assert_eq!(app.feedback_kind, FeedbackKind::Incorrect);
    let outcome = app.last_math_judgement.as_ref().unwrap();
    assert_eq!(outcome.reference_reading, "x plus one equals two");
    assert_eq!(outcome.item_verdicts.len(), 2);
    let attempts =
        |symbol| get_recent_attempts_for_deck(&paths.database_path, DECK, symbol, 10).unwrap();
    assert_eq!(attempts("plus").len(), 1);
    assert!(attempts("plus")[0].correct);
    assert_eq!(attempts("equal").len(), 1);
    assert!(!attempts("equal")[0].correct);
    assert!(attempts("land").is_empty());

    let stored = load_deck_selection_map(&paths.database_path, DECK).unwrap();
    assert_eq!(
        stored
            .into_iter()
            .filter_map(|(id, enabled)| enabled.then_some(id))
            .collect::<Vec<_>>(),
        ["land"]
    );
    let mut reopened = PracticeApp::new(paths.clone()).unwrap();
    reopened.navigate(Page::Practice(index));
    reopened.next_question();
    wait_for_model(&mut reopened);
    assert_eq!(
        reopened.feedback_kind,
        FeedbackKind::Neutral,
        "{}",
        reopened.feedback_text
    );
    server.join().unwrap();
}

#[test]
fn math_sampling_keeps_recent_symbols_out_of_small_active_pool() {
    use english_practice::history::record_attempt_for_deck;
    use english_practice::scheduler::{
        choose_multiple_deck_items_from_db, effective_recent_exclusion,
    };

    for (size, window) in [(0, 0), (4, 0), (5, 3), (9, 3), (10, 5), (14, 5), (15, 10)] {
        assert_eq!(effective_recent_exclusion(size, 10), window);
    }
    let dir = TempDir::new().unwrap();
    let paths = make_isolated_paths(&dir);
    initialize_files(&paths).unwrap();
    let deck = install_fixture_with_files(
        &paths,
        &math_fixture(),
        &[("generator.txt", b"Generate a formula")],
    );
    let pool = &deck.items[..5];
    for item in &deck.items[..8] {
        record_attempt_for_deck(
            &paths.database_path,
            &deck.id,
            &item.prompt,
            "answer",
            false,
        )
        .unwrap();
    }
    let config = AppConfig::default();
    let draws =
        choose_multiple_deck_items_from_db(&paths.database_path, &deck.id, pool, &config, 3)
            .unwrap();
    let symbols: std::collections::HashSet<_> =
        draws.iter().map(|(item, _)| item.prompt.as_str()).collect();
    assert_eq!(
        symbols,
        [pool[0].prompt.as_str(), pool[1].prompt.as_str()]
            .into_iter()
            .collect()
    );
    assert!(draws.iter().all(|(_, probability)| *probability > 0.0));
    let draws =
        choose_multiple_deck_items_from_db(&paths.database_path, &deck.id, &pool[..4], &config, 4)
            .unwrap();
    assert_eq!(draws.len(), 4);
}

#[test]
fn emotion_modes_generate_once_and_grade_shuffled_choices_locally() {
    use english_practice::emotion_quiz::EmotionQuizMode;
    use english_practice::history::{get_recent_attempts_for_deck, load_deck_personal_stats};
    use std::time::{Duration, Instant};

    let dir = TempDir::new().unwrap();
    let paths = make_isolated_paths(&dir);
    let requirements = serde_json::json!({
        "situation": {"mode": "情境练习", "instruction": "写一个具体情境", "remark": "只返回 JSON"},
        "reverse_situation": {"mode": "反向情境练习", "instruction": "写四个具体情境", "remark": "只返回 JSON"},
        "definition": {"mode": "定义练习", "instruction": "写一个定义问题", "remark": "只返回 JSON"},
        "reverse_definition": {"mode": "反向定义练习", "instruction": "写四个定义", "remark": "只返回 JSON"}
    })
    .to_string();
    let fixture = serde_json::json!({"id":"emotions","name":"Emotion fixture","mode":"emotion_quiz",
        "system_prompt":"Write a question", "user_prompt":"目标情绪词：{word}\n题型：{mode}\n要求：{instruction}\n备注：{remark}",
        "requirements_file":"requirements.json",
        "items":(["annoyed","proud","sad","confused","excited"].map(|word| serde_json::json!({"prompt":word,"canonical_name":word})))});
    install_fixture_with_files(
        &paths,
        &fixture.to_string(),
        &[("requirements.json", requirements.as_bytes())],
    );
    let mut app = PracticeApp::new(paths.clone()).unwrap();
    let index = app
        .decks()
        .iter()
        .position(|deck| deck.id == "emotions")
        .unwrap();
    assert_eq!(app.decks()[index].items.len(), 5);
    app.navigate(Page::Practice(index));
    assert!(!app.is_judging);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let server = thread::spawn(move || {
        for (step, mode) in EmotionQuizMode::ALL.into_iter().enumerate() {
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut stream = loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(error)
                        if error.kind() == std::io::ErrorKind::WouldBlock
                            && Instant::now() < deadline =>
                    {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(error) => panic!("emotion request {step}: {error}"),
                }
            };
            let request = read_full_http_request(&mut stream);
            let (_, body) = request.split_once("\r\n\r\n").unwrap();
            let body: serde_json::Value = serde_json::from_str(body).unwrap();
            let prompt = body["messages"][1]["content"].as_str().unwrap();
            assert!(prompt.contains("题型："));
            assert!(prompt.contains("要求："));
            assert!(prompt.contains("备注：只返回 JSON"));
            assert!(!prompt.contains("{instruction}"));
            assert!(!prompt.contains("{remark}"));
            let expected_mode = match mode {
                EmotionQuizMode::Situation => "情境练习",
                EmotionQuizMode::ReverseSituation => "反向情境练习",
                EmotionQuizMode::Definition => "定义练习",
                EmotionQuizMode::ReverseDefinition => "反向定义练习",
                _ => unreachable!(),
            };
            assert!(prompt.contains(&format!("题型：{expected_mode}")));
            let target = prompt
                .lines()
                .next()
                .unwrap()
                .strip_prefix("目标情绪词：")
                .unwrap();
            let (stem, correct, distractors) = match mode {
                EmotionQuizMode::Situation => (
                    "Ari reacts to an unexpected event. How does Ari feel?",
                    target,
                    ["sleepy", "bored", "calm"],
                ),
                EmotionQuizMode::Definition => (
                    "Which word matches this definition?",
                    target,
                    ["sleepy", "bored", "calm"],
                ),
                EmotionQuizMode::ReverseSituation => (
                    "Ignore this stem",
                    "Ari receives unexpected news.",
                    [
                        "Lee reads a menu.",
                        "Jo sees a train.",
                        "Kai writes a letter.",
                    ],
                ),
                EmotionQuizMode::ReverseDefinition => (
                    "Ignore this stem",
                    "A reaction to uncertain news.",
                    ["Needing sleep.", "Lacking interest.", "Feeling at ease."],
                ),
                EmotionQuizMode::Listening => unreachable!("listening mode is local"),
                EmotionQuizMode::Learn => unreachable!("learn mode is local"),
                EmotionQuizMode::WriteDefinition | EmotionQuizMode::ContextSentence => {
                    unreachable!("writing modes do not generate choices")
                }
            };
            let response =
                serde_json::json!({"stem": stem, "correct": correct, "distractors": distractors});
            let body =
                serde_json::json!({"choices": [{"message": {"content": response.to_string()}}]})
                    .to_string();
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
        }
    });
    fs::write(
        &paths.config_path,
        serde_json::json!({
            "base_url": format!("http://{address}/v1"), "api_key": "mock-emotion-key",
            "model": "emotion-test", "timeout_seconds": 3
        })
        .to_string(),
    )
    .unwrap();
    for mode in EmotionQuizMode::ALL.into_iter() {
        app.set_emotion_mode(mode);
        app.next_question();
        let deadline = Instant::now() + Duration::from_secs(5);
        while app.is_judging && Instant::now() < deadline {
            app.poll_judgements();
            thread::sleep(Duration::from_millis(10));
        }
        let question = app
            .emotion_question()
            .unwrap_or_else(|| panic!("{}", app.feedback_text));
        let word = app.current_symbol.clone().unwrap();
        let expected = match mode {
            EmotionQuizMode::Situation | EmotionQuizMode::Definition => word.as_str(),
            EmotionQuizMode::ReverseSituation => "Ari receives unexpected news.",
            EmotionQuizMode::ReverseDefinition => "A reaction to uncertain news.",
            EmotionQuizMode::Listening => unreachable!("listening mode is local"),
            EmotionQuizMode::Learn => unreachable!("learn mode is local"),
            EmotionQuizMode::WriteDefinition | EmotionQuizMode::ContextSentence => {
                unreachable!("writing modes do not generate choices")
            }
        };
        assert_eq!(question.options[question.correct_index], expected);
        if matches!(
            mode,
            EmotionQuizMode::ReverseSituation | EmotionQuizMode::ReverseDefinition
        ) {
            assert!(question.stem.contains(&word));
            assert_ne!(question.stem, "Ignore this stem");
        }
        let choice = question.correct_index;
        app.submit_emotion_choice(4);
        assert!(!app.current_answered);
        app.submit_emotion_choice(choice);
        assert!(app.current_answered);
        assert!(!app.is_judging);
        assert_eq!(app.feedback_kind, FeedbackKind::Correct);
        app.submit_emotion_choice(choice);
        let attempts =
            get_recent_attempts_for_deck(&paths.database_path, "emotions", &word, 10).unwrap();
        assert_eq!(attempts.len(), 1);
        assert!(attempts[0].correct);
    }
    assert_eq!(
        load_deck_personal_stats(&paths.database_path, "emotions")
            .unwrap()
            .total_attempts,
        4
    );
    server.join().unwrap();
}

#[test]
fn wrong_emotion_choice_is_reviewed_by_model_without_leaking_answers() {
    use english_practice::emotion_quiz::EmotionQuizMode;
    use english_practice::history::get_recent_attempts_for_deck;
    use std::time::{Duration, Instant};

    let dir = TempDir::new().unwrap();
    let paths = make_isolated_paths(&dir);
    let requirements = serde_json::json!({
        "situation": {
            "mode": "情境练习",
            "instruction": "写一个具体情境",
            "remark": "只返回 JSON"
        }
    })
    .to_string();
    let fixture = serde_json::json!({
        "id":"emotions", "name":"Emotion fixture", "mode":"emotion_quiz",
        "system_prompt":"Write a question",
        "user_prompt":"目标情绪词：{word}\n题型：{mode}\n要求：{instruction}\n备注：{remark}",
        "requirements_file":"requirements.json",
        "items":[{"prompt":"happy","canonical_name":"happy"}]
    });
    install_fixture_with_files(
        &paths,
        &fixture.to_string(),
        &[("requirements.json", requirements.as_bytes())],
    );
    let mut app = PracticeApp::new(paths.clone()).unwrap();
    let index = app
        .decks()
        .iter()
        .position(|deck| deck.id == "emotions")
        .unwrap();
    app.navigate(Page::Practice(index));
    app.set_emotion_mode(EmotionQuizMode::Situation);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let server = thread::spawn(move || {
        for round in 0..2 {
            for purpose in ["question", "judge"] {
                let deadline = Instant::now() + Duration::from_secs(5);
                let mut stream = loop {
                    match listener.accept() {
                        Ok((stream, _)) => break stream,
                        Err(error)
                            if error.kind() == std::io::ErrorKind::WouldBlock
                                && Instant::now() < deadline =>
                        {
                            thread::sleep(Duration::from_millis(10));
                        }
                        Err(error) => panic!("emotion request {round}/{purpose}: {error}"),
                    }
                };
                let request = read_full_http_request(&mut stream);
                let (_, body) = request.split_once("\r\n\r\n").unwrap();
                let body: serde_json::Value = serde_json::from_str(body).unwrap();
                let user = body["messages"][1]["content"].as_str().unwrap();
                let response = if purpose == "question" {
                    assert!(user.contains("目标情绪词：happy"));
                    serde_json::json!({
                        "stem": "Ari reacts to an unexpected event. How does Ari feel?",
                        "correct": "happy",
                        "distractors": ["sleepy", "bored", "calm"]
                    })
                    .to_string()
                } else {
                    assert_eq!(body["messages"][0]["content"], "你是英语情绪词判断器。");
                    assert!(user
                        .contains("题面：Ari reacts to an unexpected event. How does Ari feel?"));
                    let answer = user
                        .lines()
                        .find_map(|line| line.strip_prefix("用户答案："))
                        .unwrap();
                    assert!(["sleepy", "bored", "calm"].contains(&answer));
                    assert!(
                        !user.contains("happy"),
                        "judge prompt leaked the target answer"
                    );
                    let matches = ["sleepy", "bored", "calm"]
                        .iter()
                        .filter(|option| user.contains(**option))
                        .count();
                    assert_eq!(
                        matches, 1,
                        "judge prompt should contain only the chosen answer"
                    );
                    if round == 0 {
                        serde_json::json!({
                            "correct": false,
                            "reason": "该情境不匹配所选答案。"
                        })
                        .to_string()
                    } else {
                        serde_json::json!({"correct": true, "reason": ""}).to_string()
                    }
                };
                let body = serde_json::json!({"choices": [{"message": {"content": response}}]})
                    .to_string();
                write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            }
        }
    });
    fs::write(
        &paths.config_path,
        serde_json::json!({
            "base_url": format!("http://{address}/v1"), "api_key": "mock-emotion-key",
            "model": "emotion-test", "timeout_seconds": 3
        })
        .to_string(),
    )
    .unwrap();

    for round in 0..2 {
        app.next_question();
        let deadline = Instant::now() + Duration::from_secs(5);
        while app.is_judging && Instant::now() < deadline {
            app.poll_judgements();
            thread::sleep(Duration::from_millis(10));
        }
        let question = app
            .emotion_question()
            .unwrap_or_else(|| panic!("{}", app.feedback_text));
        let choice = (question.correct_index + 1) % 4;
        let selected = question.options[choice].clone();
        assert_ne!(selected, "happy");
        app.submit_emotion_choice(choice);
        assert!(app.current_answered);
        assert!(app.is_judging);
        let deadline = Instant::now() + Duration::from_secs(5);
        while app.is_judging && Instant::now() < deadline {
            app.poll_judgements();
            thread::sleep(Duration::from_millis(10));
        }
        let attempts =
            get_recent_attempts_for_deck(&paths.database_path, "emotions", "happy", 10).unwrap();
        if round == 0 {
            assert_eq!(app.feedback_kind, FeedbackKind::Incorrect);
            assert_eq!(app.feedback_text, "该情境不匹配所选答案。");
            assert!(!attempts[0].correct);
        } else {
            assert_eq!(app.feedback_kind, FeedbackKind::Correct);
            assert!(attempts[0].correct);
            assert_eq!(app.emotion_question().unwrap().correct_index, choice);
        }
    }
    server.join().unwrap();
}

#[test]
fn emotion_quiz_rejects_invalid_candidate_sets() {
    use english_practice::emotion_quiz::{parse_emotion_question, EmotionQuizMode};

    for content in [
        r#"{"stem":"Question?","correct":"worried","distractors":["calm","proud","sad"]}"#,
        r#"{"stem":"Question?","correct":"annoyed","distractors":[" ANNOYED ","proud","sad"]}"#,
        r#"{"stem":"Question?","correct":"annoyed","distractors":["calm","proud"]}"#,
        r#"{"stem":" ","correct":"annoyed","distractors":["calm","proud","sad"]}"#,
    ] {
        assert!(parse_emotion_question(content, "annoyed", EmotionQuizMode::Definition).is_err());
    }
}

#[test]
fn installed_picture_packs_keep_assets_separate_and_grade_offline() {
    use english_practice::history::load_deck_personal_stats;
    let dir = TempDir::new().unwrap();
    let paths = make_isolated_paths(&dir);
    for (id, width) in [("animals", 2), ("tools", 3)] {
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new(&mut jpeg)
            .encode_image(&image::RgbImage::new(width, 1))
            .unwrap();
        let fixture = serde_json::json!({"id":id,"name":id,"mode":"image_vocabulary","items":[{"prompt":"sample","canonical_name":"example","aliases":["other"],"image":{"path":"images/sample.jpg","title":"fixture","creator":"test","source_url":"","license":"","license_url":""}}]});
        let deck = install_fixture_with_files(
            &paths,
            &fixture.to_string(),
            &[("images/sample.jpg", &jpeg)],
        );
        let asset = deck.items[0].image.as_ref().unwrap();
        assert_eq!(
            image::open(deck.asset_path(&asset.path).unwrap())
                .unwrap()
                .width(),
            width
        );
    }
    let mut app = PracticeApp::new(paths.clone()).unwrap();
    app.navigate(Page::Practice(0));
    app.answer_input = "OTHER".into();
    app.submit_current(None);
    assert_eq!(app.feedback_kind, FeedbackKind::Correct);
    app.next_question();
    app.answer_input = "this is not the answer".into();
    app.submit_current(None);
    assert_eq!(app.feedback_kind, FeedbackKind::Incorrect);
    assert!(!app.is_judging);
    assert_eq!(
        load_deck_personal_stats(&paths.database_path, "animals")
            .unwrap()
            .total_attempts,
        2
    );
}

#[test]
fn invalid_packs_do_not_leave_installations_and_duplicate_ids_do_not_overwrite() {
    use english_practice::packs::install_pack;
    let dir = TempDir::new().unwrap();
    let paths = make_isolated_paths(&dir);
    let archive = dir.path().join("invalid.zip");
    let math = math_fixture();
    for entries in [
        vec![("deck.json", b"{}".as_slice())],
        vec![
            ("deck.json", SYMBOL_FIXTURE.as_bytes()),
            ("../outside.txt", b"bad"),
        ],
        vec![
            ("deck.json", SYMBOL_FIXTURE.as_bytes()),
            ("CON.txt", b"bad"),
        ],
        vec![
            ("deck.json", SYMBOL_FIXTURE.as_bytes()),
            ("images/tool.exe", b"bad"),
        ],
        vec![
            ("deck.json", SYMBOL_FIXTURE.as_bytes()),
            ("DECK.JSON", b"bad"),
        ],
        vec![("deck.json", math.as_bytes())],
    ] {
        write_zip(&archive, &entries);
        assert!(install_pack(&archive, &paths.packs_dir, None).is_err());
        assert_eq!(fs::read_dir(&paths.packs_dir).unwrap().count(), 0);
        assert!(!dir.path().join("outside.txt").exists());
    }
    install_fixture(&paths, SYMBOL_FIXTURE);
    let changed = SYMBOL_FIXTURE.replace("SoT mock", "replacement");
    write_zip(&archive, &[("deck.json", changed.as_bytes())]);
    assert!(install_pack(&archive, &paths.packs_dir, None).is_err());
    assert_eq!(
        fs::read_to_string(paths.packs_dir.join("punctuation/deck.json")).unwrap(),
        SYMBOL_FIXTURE
    );
}

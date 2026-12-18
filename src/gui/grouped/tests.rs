use super::*;
use crate::decks::parse_deck_json;
use crate::grouped_vocabulary::{candidate_pool, parse_grouped_question, validate_semantic_review};
use crate::history::{get_recent_attempts_for_deck, load_deck_personal_stats};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::time::{Duration, Instant};

fn fixture() -> serde_json::Value {
    serde_json::json!({"id":"grouped","name":"Grouped fixture","mode":"grouped_vocabulary",
    "system_prompt":"Generate JSON", "user_prompt":"{category}\n{target}\n{words}\n{mode}\n{instructions}",
    "items":[
        {"prompt":"chicken","canonical_name":"chicken","category":"鸡","hint":"通称"},
        {"prompt":"hen","canonical_name":"hen","category":"鸡","hint":"成年母鸡"},
        {"prompt":"chick","canonical_name":"chick","category":"鸡","hint":"幼鸡"},
        {"prompt":"rooster","canonical_name":"rooster","ambiguous_with":["cock"],"category":"鸡","hint":"成年公鸡"},
        {"prompt":"cock","canonical_name":"cock","category":"鸡","hint":"成年公鸡，另一个独立词"},
        {"prompt":"duck","canonical_name":"duck","category":"鸭","hint":"鸭通称"},
        {"prompt":"drake","canonical_name":"drake","category":"鸭","hint":"成年公鸭"}
    ]})
}

fn response(word: &str, candidates: &[String], mode: GroupedQuizMode) -> String {
    serde_json::json!({"word":word,
        "stem":if mode == GroupedQuizMode::Sentence {"The uniquely described farm bird is a ____."} else {"Identify the uniquely described farm bird."},
        "explanation":"目标的准确含义。",
        "distractors": candidates.iter().take(3).map(|word| serde_json::json!({"word":word,"reason":"不符合题干的性别或年龄条件。"})).collect::<Vec<_>>()
    }).to_string()
}

#[test]
fn rejects_changed_targets_overlapping_options_and_ambiguous_reviews() {
    let dir = tempfile::tempdir().unwrap();
    let deck = parse_deck_json(&fixture().to_string(), dir.path()).unwrap();
    let target = deck.item_for("rooster").unwrap();
    let candidates = candidate_pool(&deck, target).unwrap();
    assert!(!candidates.iter().any(|item| item.prompt == "cock"));
    assert!(!candidate_pool(&deck, deck.item_for("cock").unwrap())
        .unwrap()
        .iter()
        .any(|item| item.prompt == "rooster"));
    let ids = candidates
        .iter()
        .map(|item| item.prompt.clone())
        .collect::<Vec<_>>();
    for mode in GroupedQuizMode::ALL {
        let valid = response("rooster", &ids, mode);
        let round = parse_grouped_question(&valid, target, &candidates, mode).unwrap();
        assert!(round.question.options.contains(&"rooster".into()));
        let mut bad: serde_json::Value = serde_json::from_str(&valid).unwrap();
        bad["word"] = "hen".into();
        assert!(parse_grouped_question(&bad.to_string(), target, &candidates, mode).is_err());
        for invalid in ["cock", "rooster", "outsider"] {
            let mut bad: serde_json::Value = serde_json::from_str(&valid).unwrap();
            bad["distractors"][0]["word"] = invalid.into();
            assert!(parse_grouped_question(&bad.to_string(), target, &deck.items, mode).is_err());
        }
        let mut bad: serde_json::Value = serde_json::from_str(&valid).unwrap();
        bad["distractors"][1]["word"] = bad["distractors"][0]["word"].clone();
        assert!(parse_grouped_question(&bad.to_string(), target, &candidates, mode).is_err());
        let review = |ambiguous| {
            serde_json::json!({"answers":round.question.options.iter().map(|word| serde_json::json!({"word":word,"fits":word=="rooster" || ambiguous,"reason":"检查词义和语法。"})).collect::<Vec<_>>()}).to_string()
        };
        validate_semantic_review(&review(false), &round.question).unwrap();
        assert!(validate_semantic_review(&review(true), &round.question).is_err());
    }
    for stem in ["A rooster is a ____.", "No blank here", "Two ____ and ____"] {
        let mut bad: serde_json::Value =
            serde_json::from_str(&response("rooster", &ids, GroupedQuizMode::Sentence)).unwrap();
        bad["stem"] = stem.into();
        assert!(parse_grouped_question(
            &bad.to_string(),
            target,
            &candidates,
            GroupedQuizMode::Sentence
        )
        .is_err());
    }
    for field in ["category", "hint"] {
        let mut bad = fixture();
        bad["items"][0][field] = "".into();
        assert!(parse_deck_json(&bad.to_string(), dir.path()).is_err());
    }
    let mut bad = fixture();
    bad["items"][0]["ambiguous_with"] = serde_json::json!(["unknown"]);
    assert!(parse_deck_json(&bad.to_string(), dir.path()).is_err());
}

fn wait(app: &mut PracticeApp) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while app.is_judging && Instant::now() < deadline {
        app.poll_judgements();
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(!app.is_judging, "model timed out");
    assert_ne!(
        app.feedback_kind,
        FeedbackKind::Error,
        "{}",
        app.feedback_text
    );
}

fn read_request(listener: &TcpListener) -> (std::net::TcpStream, serde_json::Value) {
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut stream = loop {
        match listener.accept() {
            Ok((stream, _)) => break stream,
            Err(error)
                if error.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline =>
            {
                std::thread::sleep(Duration::from_millis(10))
            }
            Err(error) => panic!("{error}"),
        }
    };
    stream.set_nonblocking(false).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let n = stream.read(&mut chunk).unwrap();
        assert!(n > 0);
        bytes.extend_from_slice(&chunk[..n]);
        if let Some(end) = bytes.windows(4).position(|part| part == b"\r\n\r\n") {
            let header = String::from_utf8_lossy(&bytes[..end]);
            let length: usize = header
                .lines()
                .find_map(|line| {
                    line.to_lowercase()
                        .strip_prefix("content-length:")
                        .map(|value| value.trim().parse().unwrap())
                })
                .unwrap();
            if bytes.len() >= end + 4 + length {
                return (
                    stream,
                    serde_json::from_slice(&bytes[end + 4..end + 4 + length]).unwrap(),
                );
            }
        }
    }
}
fn send_response(mut stream: std::net::TcpStream, content: &str) {
    let body = serde_json::json!({"choices":[{"message":{"content":content}}]}).to_string();
    write!(stream,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
}

#[test]
fn adaptive_requests_keep_target_grade_only_that_word_and_ignore_cancelled_results() {
    let dir = tempfile::tempdir().unwrap();
    let paths = RuntimePaths::resolve_with(|_| None, dir.path());
    let pack = paths.packs_dir.join("grouped");
    fs::create_dir_all(&pack).unwrap();
    fs::write(pack.join("deck.json"), fixture().to_string()).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let address = listener.local_addr().unwrap();
    initialize_files(&paths).unwrap();
    fs::write(&paths.config_path, serde_json::json!({"base_url":format!("http://{address}/v1"),"api_key":"test","model":"mock","timeout_seconds":3,"recent_exclusion":0}).to_string()).unwrap();
    let server = std::thread::spawn(move || {
        for mode in GroupedQuizMode::ALL {
            let (stream, body) = read_request(&listener);
            let prompt = body["messages"][1]["content"].as_str().unwrap();
            assert!(prompt.contains(mode.label()));
            assert!(prompt.contains("三个错误选项"));
            let target: serde_json::Value = serde_json::from_str(
                prompt
                    .lines()
                    .find_map(|line| line.strip_prefix("指定目标："))
                    .unwrap(),
            )
            .unwrap();
            let pool: Vec<serde_json::Value> = serde_json::from_str(
                prompt
                    .lines()
                    .find_map(|line| line.strip_prefix("候选池："))
                    .unwrap(),
            )
            .unwrap();
            let ids = pool
                .iter()
                .map(|item| item["id"].as_str().unwrap().to_owned())
                .collect::<Vec<_>>();
            let word = target["id"].as_str().unwrap();
            send_response(stream, &response(word, &ids, mode));
            let (stream, body) = read_request(&listener);
            let audit: serde_json::Value =
                serde_json::from_str(body["messages"][1]["content"].as_str().unwrap()).unwrap();
            let answers = audit["options"].as_array().unwrap().iter().map(|item| serde_json::json!({"word":item["id"],"fits":item["id"]==word,"reason":"Mock semantic check"})).collect::<Vec<_>>();
            send_response(stream, &serde_json::json!({"answers":answers}).to_string());
        }
    });
    let mut app = PracticeApp::new(paths.clone()).unwrap();
    let index = app
        .decks
        .iter()
        .position(|deck| deck.id == "grouped")
        .unwrap();
    app.navigate(Page::Practice(index));
    for (n, mode) in GroupedQuizMode::ALL.into_iter().enumerate() {
        app.reset_grouped_round();
        app.grouped_mode = mode;
        app.next_question();
        wait(&mut app);
        let ctx = egui::Context::default();
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default()
                .show(ctx, |ui| app.render_grouped_practice(ui, ctx, index));
        });
        let word = app.current_symbol.clone().unwrap();
        assert!(app
            .grouped_round
            .as_ref()
            .unwrap()
            .question
            .options
            .contains(&word));
        app.answer_input = word.clone();
        app.submit_current(None);
        assert_eq!(app.feedback_kind, FeedbackKind::Correct);
        app.submit_current(None);
        assert_eq!(
            load_deck_personal_stats(&paths.database_path, "grouped")
                .unwrap()
                .total_attempts,
            n + 1
        );
    }
    server.join().unwrap();
    // The two spellings are independent targets and records, never aliases.
    let deck = app.decks[index].clone();
    let target = deck.item_for("rooster").unwrap();
    let pool = candidate_pool(&deck, target).unwrap();
    let ids = pool
        .iter()
        .map(|item| item.prompt.clone())
        .collect::<Vec<_>>();
    let round = || {
        parse_grouped_question(
            &response("rooster", &ids, GroupedQuizMode::Sentence),
            target,
            &pool,
            GroupedQuizMode::Sentence,
        )
        .unwrap()
    };
    let before = get_recent_attempts_for_deck(&paths.database_path, "grouped", "cock", 10)
        .unwrap()
        .len();
    app.current_answered = false;
    app.grouped_round = Some(round());
    app.answer_input = "cock".into();
    app.submit_current(None);
    assert_eq!(app.feedback_kind, FeedbackKind::Incorrect);
    assert_eq!(
        get_recent_attempts_for_deck(&paths.database_path, "grouped", "cock", 10)
            .unwrap()
            .len(),
        before
    );
    app.reset_grouped_round(); // cancellation/skip never records
    let request_id = 900;
    app.active_request_id = Some(request_id);
    app.in_flight.insert(request_id);
    app.is_judging = true;
    app.reset_grouped_round();
    app.tx
        .send(AsyncJudgement {
            request_id,
            result: PracticeResult::GroupedRound(Ok(round())),
        })
        .unwrap();
    app.poll_judgements();
    assert!(app.grouped_round.is_none());
    assert!(app.in_flight.is_empty());
    assert_eq!(
        load_deck_personal_stats(&paths.database_path, "grouped")
            .unwrap()
            .total_attempts,
        4
    );
    let zip = dir.path().join("grouped.zip");
    crate::packs::export_pack(&deck, &zip).unwrap();
    let installed = crate::packs::install_pack(&zip, &dir.path().join("other"), None).unwrap();
    assert_eq!(installed.items, deck.items);
    assert_eq!(
        installed.item_for("rooster").unwrap().ambiguous_with,
        ["cock"]
    );
}

#[test]
fn mistakes_increase_target_weight_not_distractor_weight() {
    let dir = tempfile::tempdir().unwrap();
    let paths = RuntimePaths::resolve_with(|_| None, dir.path());
    initialize_files(&paths).unwrap();
    let deck = parse_deck_json(&fixture().to_string(), dir.path()).unwrap();
    for _ in 0..8 {
        record_attempt_for_deck(&paths.database_path, &deck.id, "hen", "wrong", false).unwrap();
        record_attempt_for_deck(&paths.database_path, &deck.id, "chick", "chick", true).unwrap();
    }
    let config = AppConfig {
        recent_exclusion: 0,
        ..AppConfig::default()
    };
    let weights = crate::scheduler::compute_deck_pool_probabilities_from_db(
        &paths.database_path,
        &deck.id,
        &deck.items,
        &config,
    )
    .unwrap();
    assert!(weights["hen"] > weights["chick"]);
    assert_eq!(weights["duck"], weights["drake"]);
}

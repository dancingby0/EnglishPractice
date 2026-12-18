use super::*;
use crate::decks::{read_deck, DEFAULT_DECK_ID};
use std::time::Duration;

fn write_test_pack(path: &Path, id: &str, name: &str, items: &[(&str, &str)]) {
    use std::io::Write;
    let mut zip = zip::ZipWriter::new(fs::File::create(path).unwrap());
    zip.start_file("deck.json", zip::write::SimpleFileOptions::default())
        .unwrap();
    let items = items
        .iter()
        .map(|(prompt, answer)| serde_json::json!({"prompt": prompt, "canonical_name": answer}))
        .collect::<Vec<_>>();
    let deck = serde_json::json!({"id": id, "name": name, "items": items});
    zip.write_all(&serde_json::to_vec(&deck).unwrap()).unwrap();
    zip.finish().unwrap();
}

fn new_test_app(root: &Path) -> PracticeApp {
    let paths = RuntimePaths::resolve_with(|_| None, root);
    let installed = paths.packs_dir.join(DEFAULT_DECK_ID);
    fs::create_dir_all(&installed).unwrap();
    fs::write(installed.join("deck.json"), r#"{"id":"punctuation","name":"test", "items":[{"prompt":"?","canonical_name":"question mark"},{"prompt":"!","canonical_name":"exclamation mark"}]}"#).unwrap();
    PracticeApp::new(paths).unwrap()
}

#[test]
fn skipped_requests_count_until_finished_and_local_answers_still_work() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = new_test_app(dir.path());
    let index = app
        .decks
        .iter()
        .position(|deck| deck.id == DEFAULT_DECK_ID)
        .unwrap();
    app.navigate(Page::Practice(index));
    let mut workers = Vec::new();
    for _ in 0..2 {
        let old = app.current_symbol.clone();
        let (finish, wait) = mpsc::channel();
        workers.push(finish);
        app.start_model_request("pending", None, move || {
            wait.recv_timeout(Duration::from_secs(5)).unwrap();
            PracticeResult::WorkerError
        });
        assert!(app.is_judging);
        app.next_question();
        assert_ne!(app.current_symbol, old);
        assert!(!app.is_judging);
    }
    assert_eq!(app.in_flight.len(), 2);
    app.start_model_request("pending", None, || {
        unreachable!("must not start at capacity")
    });
    assert_eq!(app.request_counter, 2);
    assert!(app.feedback_text.contains("2/2"));
    let item = app.decks[index]
        .item_for(app.current_symbol.as_deref().unwrap())
        .unwrap();
    app.answer_input = item.canonical_name.clone();
    app.submit_current(None);
    assert_eq!(app.feedback_kind, FeedbackKind::Correct);
    assert_eq!(app.in_flight.len(), 2);

    workers.remove(0).send(()).unwrap();
    let message = app.rx.recv_timeout(Duration::from_secs(5)).unwrap();
    app.tx.send(message).unwrap();
    app.poll_judgements();
    assert_eq!(app.in_flight.len(), 1);
    assert_eq!(app.feedback_kind, FeedbackKind::Correct);
    assert_eq!(
        load_deck_personal_stats(&app.paths.database_path, DEFAULT_DECK_ID)
            .unwrap()
            .total_attempts,
        1
    );
    workers.pop().unwrap().send(()).unwrap();
}

#[test]
fn emotion_writing_discards_late_generation_and_grading_results() {
    for leave_page in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let mut app = new_test_app(dir.path());
        let index = app
            .decks
            .iter()
            .position(|deck| deck.id == DEFAULT_DECK_ID)
            .unwrap();
        app.navigate(Page::Practice(index));
        app.set_emotion_mode(EmotionQuizMode::ContextSentence);
        for grading in [false, true] {
            let (finish, wait) = mpsc::channel();
            app.start_model_request("pending", None, move || {
                wait.recv_timeout(Duration::from_secs(5)).unwrap();
                if grading {
                    PracticeResult::EmotionSentenceJudgement {
                        deck_id: DEFAULT_DECK_ID.into(),
                        word: "?".into(),
                        answer: "stale sentence".into(),
                        outcome: Ok(EmotionJudgement {
                            correct: true,
                            reason: "stale feedback".into(),
                        }),
                    }
                } else {
                    PracticeResult::EmotionScenario(Ok(EmotionScenario {
                        context: "stale scenario".into(),
                    }))
                }
            });
            if leave_page {
                app.navigate(Page::Home);
            } else {
                app.set_emotion_mode(if grading {
                    EmotionQuizMode::ContextSentence
                } else {
                    EmotionQuizMode::WriteDefinition
                });
            }
            finish.send(()).unwrap();
            let message = app.rx.recv_timeout(Duration::from_secs(5)).unwrap();
            app.tx.send(message).unwrap();
            app.poll_judgements();
            assert!(app.emotion_scenario.is_none());
            assert!(!app.current_answered);
            assert!(app.feedback_text.is_empty());
            assert!(app.in_flight.is_empty());
            assert_eq!(
                load_deck_personal_stats(&app.paths.database_path, DEFAULT_DECK_ID)
                    .unwrap()
                    .total_attempts,
                0
            );
        }
    }
}

#[test]
fn local_mode_records_a_miss_without_starting_a_model_request() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = new_test_app(dir.path());
    fs::write(
        &app.paths.config_path,
        r#"{"judge_mode":"local","max_concurrent_model_requests":1}"#,
    )
    .unwrap();
    let index = app
        .decks
        .iter()
        .position(|deck| deck.id == DEFAULT_DECK_ID)
        .unwrap();
    app.navigate(Page::Practice(index));
    assert_eq!(app.config.max_concurrent_model_requests, 1);
    app.answer_input = "not a punctuation name".into();
    app.submit_current(None);
    assert_eq!(app.feedback_kind, FeedbackKind::Incorrect);
    assert!(app.current_answered);
    assert!(app.in_flight.is_empty());
}

#[test]
fn importing_a_pack_refreshes_the_home_catalog_without_restart() {
    let dir = tempfile::tempdir().unwrap();
    let paths = RuntimePaths::resolve_with(|_| None, dir.path());
    let mut app = PracticeApp::new(paths).unwrap();
    assert_eq!(app.decks().len(), 1);
    assert_eq!(app.decks()[0].id, crate::chinese_english::PARENT_DECK_ID);
    app.navigate(Page::Add);

    let archive = dir.path().join("sample.zip");
    write_test_pack(&archive, "sample", "Sample", &[("A", "a")]);
    app.inspect_import_batch(vec![archive]);
    let ctx = egui::Context::default();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while app.import_rx.is_some() && std::time::Instant::now() < deadline {
        app.poll_pack_import(&ctx);
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(app.import_result, Some(Ok("已导入：Sample".into())));
    assert_eq!(app.page(), Page::Home);
    assert_eq!(app.decks()[0].id, "sample");
}

#[test]
fn chinese_english_practice_works_without_a_config_or_model_key() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("words");
    fs::create_dir_all(&source).unwrap();
    fs::write(source.join("animals.txt"), "猫,cat\n狗,dog\n").unwrap();
    let mut app = new_test_app(dir.path());
    app.chinese_english_source = source;
    app.navigate(Page::ChineseEnglishSelect);
    let index = app
        .decks
        .iter()
        .position(|deck| deck.name == "animals")
        .unwrap();
    fs::remove_file(&app.paths.config_path).unwrap();
    app.navigate(Page::Practice(index));
    let item = app
        .active_deck()
        .unwrap()
        .item_for(app.current_symbol.as_deref().unwrap())
        .unwrap();
    assert!(matches!(item.display_title(), "猫" | "狗"));
    app.answer_input = item.canonical_name.clone();
    app.submit_current(None);
    assert_eq!(app.feedback_kind, FeedbackKind::Correct);
    assert!(app.current_answered);
    assert!(app.in_flight.is_empty());
}

#[test]
fn chinese_english_categories_export_and_reimport_as_packs() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("words");
    fs::create_dir_all(&source).unwrap();
    fs::write(source.join("animals.txt"), "猫,cat\n猫,kitten\n狗,dog\n").unwrap();
    let mut app = new_test_app(dir.path());
    app.chinese_english_source = source;
    app.navigate(Page::ChineseEnglishSelect);
    let index = app
        .decks
        .iter()
        .position(|deck| deck.name == "animals")
        .unwrap();
    let generated = app.decks[index].clone();
    assert!(app.chinese_english_generated.contains(&generated.id));

    let archive = dir.path().join("exports/animals.zip");
    crate::packs::export_pack_definition(&generated, &archive).unwrap();
    let installed = crate::packs::install_pack(
        &archive,
        &app.paths.packs_dir,
        Some(&app.paths.resources_dir),
    )
    .unwrap();
    assert_eq!(installed.id, generated.id);
    assert_eq!(installed.mode, DeckMode::ChineseToEnglish);
    assert_eq!(installed.items.len(), 2);
    assert_eq!(installed.items[0].prompt, "猫");
    assert_eq!(installed.items[0].canonical_name, "cat");
    assert!(installed.items[0].matches_answer("CAT").is_some());
    assert!(installed.items[0].matches_answer("KITTEN").is_some());

    app.refresh_catalog_from_disk();
    assert!(app
        .decks
        .iter()
        .any(|deck| deck.id == crate::chinese_english::PARENT_DECK_ID));
    app.navigate(Page::ChineseEnglishSelect);
    let matches: Vec<_> = app
        .decks
        .iter()
        .filter(|deck| deck.name == "animals")
        .collect();
    assert_eq!(matches.len(), 1);
    assert_eq!(
        matches[0].asset_root,
        app.paths.packs_dir.join(&installed.id)
    );
    assert!(!app.chinese_english_generated.contains(&installed.id));

    let installed_index = app
        .decks
        .iter()
        .position(|deck| deck.id == installed.id)
        .unwrap();
    fs::remove_file(&app.paths.config_path).unwrap();
    app.navigate(Page::Practice(installed_index));
    let item = app
        .active_deck()
        .unwrap()
        .item_for(app.current_symbol.as_deref().unwrap())
        .unwrap();
    let answer = item.canonical_name.clone();
    app.answer_input = answer.to_uppercase();
    app.submit_current(None);
    assert_eq!(app.feedback_kind, FeedbackKind::Correct);
    assert!(app.current_answered);
    assert!(app.in_flight.is_empty());
}

#[test]
fn text_vocabulary_uses_display_label_as_the_practice_prompt() {
    let dir = tempfile::tempdir().unwrap();
    let deck_dir = dir.path().join("english_vocabulary");
    fs::create_dir_all(&deck_dir).unwrap();
    fs::write(
        deck_dir.join("deck.json"),
        r#"{"id":"english_vocabulary","name":"英语词汇","items":[{"prompt":"legitimately","display_label":"合法地","canonical_name":"legitimately"}]}"#,
    )
    .unwrap();
    let deck = read_deck(&deck_dir.join("deck.json"), &deck_dir).unwrap();
    let item = deck.item_for("legitimately").unwrap();
    assert_eq!(item.display_title(), "合法地");
    assert_eq!(item.canonical_name, "legitimately");
}

#[test]
fn duplicate_batch_prompts_and_skip_keeps_the_first_pack() {
    use crate::packs::ImportConflictPolicy;
    let dir = tempfile::tempdir().unwrap();
    let paths = RuntimePaths::resolve_with(|_| None, dir.path());
    let mut app = PracticeApp::new(paths).unwrap();
    let first = dir.path().join("first.zip");
    let second = dir.path().join("second.zip");
    write_test_pack(&first, "same", "First", &[("A", "first")]);
    write_test_pack(&second, "same", "Second", &[("B", "second")]);
    app.inspect_import_batch(vec![first.clone(), second.clone()]);
    let ctx = egui::Context::default();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while app.import_rx.is_some() && std::time::Instant::now() < deadline {
        app.poll_pack_import(&ctx);
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(app.pending_import.as_ref().unwrap().conflicts, vec!["same"]);
    let archives = app.pending_import.take().unwrap().archives;
    app.start_pack_import(archives, ImportConflictPolicy::Skip);
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while app.import_rx.is_some() && std::time::Instant::now() < deadline {
        app.poll_pack_import(&ctx);
        std::thread::sleep(Duration::from_millis(10));
    }
    let installed = read_deck(
        &app.paths.packs_dir.join("same/deck.json"),
        &app.paths.packs_dir.join("same"),
    )
    .unwrap();
    assert_eq!(installed.name, "First");
    assert!(app
        .import_result
        .as_ref()
        .unwrap()
        .as_ref()
        .unwrap()
        .contains("本批次中已有相同 ID"));
}

#[test]
fn duplicate_batch_overwrite_replaces_content_without_touching_history() {
    use crate::packs::{install_pack_with_policy, ImportConflictPolicy};
    let dir = tempfile::tempdir().unwrap();
    let paths = RuntimePaths::resolve_with(|_| None, dir.path());
    let old = dir.path().join("old.zip");
    let new = dir.path().join("new.zip");
    write_test_pack(&old, "same", "Old", &[("A", "old")]);
    write_test_pack(&new, "same", "New", &[("B", "new")]);
    install_pack_with_policy(&old, &paths.packs_dir, None, ImportConflictPolicy::Skip).unwrap();
    install_pack_with_policy(
        &new,
        &paths.packs_dir,
        None,
        ImportConflictPolicy::Overwrite,
    )
    .unwrap();
    let installed = read_deck(
        &paths.packs_dir.join("same/deck.json"),
        &paths.packs_dir.join("same"),
    )
    .unwrap();
    assert_eq!(installed.name, "New");
    assert_eq!(installed.items.len(), 1);
    assert!(installed.items.iter().any(|item| item.prompt == "B"));
}

#[test]
fn incremental_merge_keeps_existing_items_and_prefers_incoming_prompt_and_assets() {
    use crate::packs::{install_pack_with_policy, ImportConflictPolicy};
    let dir = tempfile::tempdir().unwrap();
    let paths = RuntimePaths::resolve_with(|_| None, dir.path());
    let old = dir.path().join("old.zip");
    let new = dir.path().join("new.zip");
    write_test_pack(&old, "same", "Old", &[("A", "old"), ("B", "kept")]);
    write_test_pack(&new, "same", "New", &[("A", "updated"), ("C", "added")]);
    install_pack_with_policy(&old, &paths.packs_dir, None, ImportConflictPolicy::Skip).unwrap();
    install_pack_with_policy(
        &new,
        &paths.packs_dir,
        None,
        ImportConflictPolicy::Incremental,
    )
    .unwrap();
    let installed = read_deck(
        &paths.packs_dir.join("same/deck.json"),
        &paths.packs_dir.join("same"),
    )
    .unwrap();
    assert_eq!(installed.name, "New");
    assert_eq!(installed.items.len(), 3);
    assert_eq!(installed.item_for("A").unwrap().canonical_name, "updated");
    assert_eq!(installed.item_for("B").unwrap().canonical_name, "kept");
    assert_eq!(installed.item_for("C").unwrap().canonical_name, "added");
}

#[test]
fn export_pack_round_trips_without_changing_the_installed_pack() {
    use crate::packs::{export_pack, install_pack};
    use std::io::Write;

    let dir = tempfile::tempdir().unwrap();
    let paths = RuntimePaths::resolve_with(|_| None, dir.path());
    fs::create_dir_all(&paths.packs_dir).unwrap();
    let source = dir.path().join("source.zip");
    let mut zip = zip::ZipWriter::new(fs::File::create(&source).unwrap());
    zip.start_file("deck.json", zip::write::SimpleFileOptions::default())
        .unwrap();
    zip.write_all(
        br#"{"id":"sample","name":"Sample","items":[{"prompt":"A","canonical_name":"a"}]}"#,
    )
    .unwrap();
    zip.finish().unwrap();

    let deck = install_pack(&source, &paths.packs_dir, None).unwrap();
    let before = fs::read(deck.asset_root.join("deck.json")).unwrap();
    let destination = dir.path().join("exports/sample-copy.zip");
    export_pack(&deck, &destination).unwrap();
    let imported = tempfile::tempdir().unwrap();
    let copy = install_pack(&destination, imported.path(), None).unwrap();
    assert_eq!(copy.id, "sample");
    assert_eq!(fs::read(deck.asset_root.join("deck.json")).unwrap(), before);
}

#[test]
fn deleting_a_deck_removes_its_files_and_practice_records() {
    let dir = tempfile::tempdir().unwrap();
    let paths = RuntimePaths::resolve_with(|_| None, dir.path());
    fs::create_dir_all(paths.packs_dir.join(DEFAULT_DECK_ID)).unwrap();
    fs::write(
        paths.packs_dir.join(DEFAULT_DECK_ID).join("deck.json"),
        r#"{"id":"punctuation","name":"test","items":[{"prompt":"?","canonical_name":"question mark"}]}"#,
    )
    .unwrap();
    let other = dir.path().join("other.zip");
    write_test_pack(&other, "other", "Other", &[("x", "y")]);
    crate::packs::install_pack(&other, &paths.packs_dir, None).unwrap();
    let mut app = PracticeApp::new(paths).unwrap();

    let index = app
        .decks
        .iter()
        .position(|deck| deck.id == DEFAULT_DECK_ID)
        .unwrap();
    let selected = std::collections::HashSet::from(["?".to_string()]);
    crate::history::record_attempt_for_deck(
        &app.paths.database_path,
        DEFAULT_DECK_ID,
        "?",
        "question mark",
        true,
    )
    .unwrap();
    crate::history::record_attempt_for_deck(&app.paths.database_path, "other", "x", "y", false)
        .unwrap();
    crate::history::set_user_bias_for_deck(&app.paths.database_path, DEFAULT_DECK_ID, "?", 2.0)
        .unwrap();
    crate::history::save_deck_selection_set(
        &app.paths.database_path,
        DEFAULT_DECK_ID,
        &app.decks[index].items,
        &selected,
    )
    .unwrap();

    let default_dir = app.paths.packs_dir.join(DEFAULT_DECK_ID);
    app.delete_deck(DEFAULT_DECK_ID);
    assert_eq!(app.feedback_kind, FeedbackKind::Neutral);
    assert!(!default_dir.exists());
    assert!(!app.decks.iter().any(|deck| deck.id == DEFAULT_DECK_ID));
    assert!(app.decks.iter().any(|deck| deck.id == "other"));
    assert!(app
        .decks
        .iter()
        .any(|deck| deck.id == crate::chinese_english::PARENT_DECK_ID));

    assert_eq!(
        crate::history::load_deck_personal_stats(&app.paths.database_path, DEFAULT_DECK_ID)
            .unwrap()
            .total_attempts,
        0
    );
    assert_eq!(
        crate::history::load_deck_personal_stats(&app.paths.database_path, "other")
            .unwrap()
            .total_attempts,
        1
    );
    assert_eq!(
        crate::history::get_user_bias_for_deck(&app.paths.database_path, DEFAULT_DECK_ID, "?")
            .unwrap(),
        0.0
    );
    assert!(
        crate::history::load_deck_selection_map(&app.paths.database_path, DEFAULT_DECK_ID)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn uninstall_refuses_directories_outside_pack_roots() {
    let dir = tempfile::tempdir().unwrap();
    let outside = dir.path().join("source");
    fs::create_dir_all(&outside).unwrap();
    fs::write(outside.join("deck.json"), "{}").unwrap();
    let mut deck = crate::chinese_english::parent_deck();
    deck.asset_root = outside.clone();
    let result = crate::packs::uninstall_pack(
        &deck,
        &dir.path().join("packs"),
        &dir.path().join("resources"),
    );
    assert!(result.is_err());
    assert!(outside.exists());
}

#[test]
fn emotion_group_training_persists_and_jumps_groups() {
    use crate::emotion_quiz::EmotionTrainingMode;

    let dir = tempfile::tempdir().unwrap();
    let paths = RuntimePaths::resolve_with(|_| None, dir.path());
    let installed = paths.packs_dir.join("emotions");
    fs::create_dir_all(&installed).unwrap();
    fs::write(
        installed.join("deck.json"),
        r#"{"id":"emotions","name":"Emotion fixture","mode":"emotion_quiz","system_prompt":"sys","user_prompt":"{word} {meaning}","items":[{"prompt":"happy","canonical_name":"happy"},{"prompt":"sad","canonical_name":"sad"},{"prompt":"angry","canonical_name":"angry"},{"prompt":"calm","canonical_name":"calm"},{"prompt":"proud","canonical_name":"proud"}]}"#,
    )
    .unwrap();
    let mut app = PracticeApp::new(paths.clone()).unwrap();
    let index = app
        .decks
        .iter()
        .position(|deck| deck.id == "emotions")
        .unwrap();

    app.set_emotion_group_size(index, 2);
    assert_eq!(
        app.emotion_training
            .groups
            .iter()
            .map(Vec::len)
            .collect::<Vec<_>>(),
        vec![2, 2, 1]
    );
    assert_eq!(app.emotion_training.mode, EmotionTrainingMode::Random);
    app.set_emotion_training_mode(index, EmotionTrainingMode::Grouped);
    app.jump_emotion_group(index, 2);
    assert_eq!(app.emotion_training.mode, EmotionTrainingMode::Grouped);
    assert_eq!(app.emotion_training.current_group, 2);

    let stored = crate::history::load_emotion_group_state(&paths.database_path, "emotions")
        .unwrap()
        .unwrap();
    assert_eq!(stored, app.emotion_training);

    let mut restarted = PracticeApp::new(paths).unwrap();
    let restarted_index = restarted
        .decks
        .iter()
        .position(|deck| deck.id == "emotions")
        .unwrap();
    restarted.ensure_emotion_group_state(restarted_index);
    assert_eq!(restarted.emotion_training, stored);
}

#[test]
fn emotion_listening_mode_is_local_and_accepts_dictation() {
    use crate::emotion_quiz::EmotionQuizMode;

    let dir = tempfile::tempdir().unwrap();
    let paths = RuntimePaths::resolve_with(|_| None, dir.path());
    let installed = paths.packs_dir.join("emotions");
    fs::create_dir_all(installed.join("audio")).unwrap();
    fs::write(installed.join("audio/happy.ogg"), b"OggS test fixture").unwrap();
    fs::write(
        installed.join("deck.json"),
        r#"{"id":"emotions","name":"Emotion fixture","mode":"emotion_quiz","system_prompt":"sys","user_prompt":"{word} {meaning}","items":[{"prompt":"happy","canonical_name":"feeling pleasure","phonetic":"/ˈhæpi/","audio":"audio/happy.ogg"}]}"#,
    )
    .unwrap();
    let mut app = PracticeApp::new(paths.clone()).unwrap();
    let index = app
        .decks
        .iter()
        .position(|deck| deck.id == "emotions")
        .unwrap();
    app.navigate(Page::Practice(index));
    app.set_emotion_mode(EmotionQuizMode::Listening);
    app.next_question();
    assert!(!app.is_judging, "listening mode must not call the model");
    let question = app.emotion_question().unwrap();
    assert!(question.listening);
    assert_eq!(question.answer.as_deref(), Some("happy"));
    assert!(question
        .phonetic
        .as_deref()
        .is_some_and(|value| value.contains("hæpi")));

    app.answer_input = "  Happy ".to_owned();
    app.submit_emotion_dictation();
    assert!(app.current_answered);
    assert_eq!(app.feedback_kind, FeedbackKind::Correct);

    app.next_question();
    app.submit_emotion_dont_know();
    assert!(app.current_answered);
    assert_eq!(app.feedback_kind, FeedbackKind::Incorrect);
    assert!(app.feedback_text.contains("happy"));
}

#[test]
fn emotion_learn_mode_uses_current_group_without_model_request() {
    use crate::emotion_quiz::EmotionQuizMode;

    let dir = tempfile::tempdir().unwrap();
    let paths = RuntimePaths::resolve_with(|_| None, dir.path());
    let installed = paths.packs_dir.join("emotions");
    fs::create_dir_all(&installed).unwrap();
    fs::write(
        installed.join("deck.json"),
        r#"{"id":"emotions","name":"Emotion fixture","mode":"emotion_quiz","system_prompt":"sys","user_prompt":"{word} {meaning}","items":[{"prompt":"happy","canonical_name":"happy","phonetic":"/ˈhæpi/"},{"prompt":"sad","canonical_name":"sad"},{"prompt":"angry","canonical_name":"angry"}]}"#,
    )
    .unwrap();
    let mut app = PracticeApp::new(paths).unwrap();
    let index = app
        .decks
        .iter()
        .position(|deck| deck.id == "emotions")
        .unwrap();
    app.navigate(Page::Practice(index));
    let (finish, wait) = mpsc::channel();
    app.start_model_request("pending", None, move || {
        wait.recv_timeout(Duration::from_secs(5)).unwrap();
        PracticeResult::WorkerError
    });
    assert!(app.is_judging);
    app.set_emotion_mode(EmotionQuizMode::Learn);
    assert!(!app.is_judging);
    finish.send(()).unwrap();
    let message = app.rx.recv_timeout(Duration::from_secs(5)).unwrap();
    app.tx.send(message).unwrap();
    app.poll_judgements();
    assert!(app.emotion_question().is_none());
    assert_eq!(app.feedback_kind, FeedbackKind::Neutral);
    app.next_question();
    assert!(!app.is_judging, "learn mode must not call the model");
    assert!(app.emotion_question().is_none());

    app.set_emotion_group_size(index, 2);
    assert_eq!(app.emotion_learn_items(index).len(), 2);
    app.jump_emotion_group(index, 1);
    let items = app.emotion_learn_items(index);
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].prompt, app.emotion_training.groups[1][0]);
    let happy = app.decks[index]
        .items
        .iter()
        .find(|item| item.prompt == "happy")
        .unwrap();
    assert_eq!(happy.phonetic.as_deref(), Some("/ˈhæpi/"));
}

#[test]
fn public_config_matches_defaults() {
    let config = AppConfig::from_json_str(
        include_str!("../../config/config.example.json"),
        Path::new("config/config.example.json"),
    )
    .unwrap();
    assert_eq!(config, AppConfig::default());
    assert_eq!(config.max_concurrent_model_requests, 2);
}

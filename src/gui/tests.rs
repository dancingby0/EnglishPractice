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
    assert!(app.decks().is_empty());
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
fn public_config_matches_defaults() {
    let config = AppConfig::from_json_str(
        include_str!("../../config/config.example.json"),
        Path::new("config/config.example.json"),
    )
    .unwrap();
    assert_eq!(config, AppConfig::default());
    assert_eq!(config.max_concurrent_model_requests, 2);
}

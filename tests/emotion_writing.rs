use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::{Duration, Instant};

use english_practice::config::RuntimePaths;
use english_practice::emotion_quiz::EmotionQuizMode;
use english_practice::gui::{FeedbackKind, Page, PracticeApp};
use english_practice::history::get_recent_attempts_for_deck;
use serde_json::{json, Value};

fn wait_for_model(app: &mut PracticeApp) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while app.is_judging && Instant::now() < deadline {
        app.poll_judgements();
        thread::sleep(Duration::from_millis(5));
    }
    assert!(!app.is_judging, "{}", app.feedback_text);
}

fn read_request(stream: &mut std::net::TcpStream) -> Value {
    stream.set_nonblocking(false).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let mut bytes = Vec::new();
    loop {
        let mut chunk = [0; 4096];
        let count = stream.read(&mut chunk).unwrap();
        assert!(count > 0, "incomplete HTTP request");
        bytes.extend_from_slice(&chunk[..count]);
        if let Some(end) = bytes.windows(4).position(|part| part == b"\r\n\r\n") {
            let headers = String::from_utf8_lossy(&bytes[..end]);
            let length: usize = headers
                .lines()
                .find_map(|line| {
                    let (key, value) = line.split_once(':')?;
                    key.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse().unwrap())
                })
                .unwrap();
            if bytes.len() >= end + 4 + length {
                return serde_json::from_slice(&bytes[end + 4..end + 4 + length]).unwrap();
            }
        }
    }
}

#[test]
fn emotion_writing_generates_grades_retries_and_records_once() {
    let dir = tempfile::tempdir().unwrap();
    let paths = RuntimePaths::resolve_with(|_| None, dir.path());
    let installed = paths.packs_dir.join("emotions");
    fs::create_dir_all(&installed).unwrap();
    fs::write(installed.join("deck.json"), json!({
        "id":"emotions", "name":"Emotion writing fixture", "mode":"emotion_quiz",
        "system_prompt":"Generate vocabulary practice", "user_prompt":"Target: {word}\nMeaning: {meaning}\n{mode}\n{instruction}\n{remark}",
        "requirements_file":"requirements.json",
        "items":[{"prompt":"proud","canonical_name":"pleased with an achievement"}]
    }).to_string()).unwrap();
    fs::write(installed.join("requirements.json"), json!({
        "context_sentence":{"mode":"Sentence practice","instruction":"Return JSON context for one English sentence.","remark":"Do not reveal a ready-made answer."},
        "write_definition":{"mode":"Definition practice","instruction":"Accept valid paraphrases.","remark":"Pack-specific grading note."}
    }).to_string()).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    fs::write(
        &paths.config_path,
        json!({
            "base_url":format!("http://{address}/v1"), "api_key":"mock-writing-key",
            "model":"writing-test", "timeout_seconds":3
        })
        .to_string(),
    )
    .unwrap();
    let server = thread::spawn(move || {
        let responses = [
            json!({"context":" "}).to_string(),
            json!({"context":"中文情境"}).to_string(),
            "not JSON".to_owned(),
            json!({"context":"Your sister wins a science prize after months of work."}).to_string(),
            "invalid judgement".to_owned(),
            json!({"correct":false,"reason":"Use the target word to describe your reaction."})
                .to_string(),
            json!({"context":"Your sister wins a science prize after months of work."}).to_string(),
            json!({"correct":true,"reason":"The sentence uses proud naturally."}).to_string(),
            json!({"correct":true,"reason":"A valid paraphrase."}).to_string(),
        ];
        for (step, response) in responses.into_iter().enumerate() {
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut stream = loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(error)
                        if error.kind() == std::io::ErrorKind::WouldBlock
                            && Instant::now() < deadline =>
                    {
                        thread::sleep(Duration::from_millis(5))
                    }
                    Err(error) => panic!("request {step}: {error}"),
                }
            };
            let body = read_request(&mut stream);
            assert_eq!(body["messages"].as_array().unwrap().len(), 2);
            let prompt = body["messages"][1]["content"].as_str().unwrap();
            if [0, 1, 2, 3, 6].contains(&step) {
                assert!(prompt.contains("Target: proud"));
                assert!(prompt.contains("pleased with an achievement"));
                assert!(prompt.contains("Return JSON context"));
                assert!(prompt.contains("Do not reveal a ready-made answer."));
                assert!(!prompt.contains("{instruction}"));
            } else if step == 8 {
                assert!(prompt.contains("Accept valid paraphrases."));
                assert!(prompt.contains("Pack-specific grading note."));
                assert!(prompt.contains("pleased about something you achieved"));
            } else {
                assert!(prompt.contains("Target word: proud"));
                assert!(prompt.contains("Situation: Your sister wins a science prize"));
                assert!(prompt.contains("Student's sentence:"));
                assert_eq!(body["temperature"], 0.0);
            }
            let body = json!({"choices":[{"message":{"content":response}}]}).to_string();
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
        }
    });

    let mut app = PracticeApp::new(paths.clone()).unwrap();
    let index = app
        .decks()
        .iter()
        .position(|deck| deck.id == "emotions")
        .unwrap();
    app.navigate(Page::Practice(index));
    app.set_emotion_mode(EmotionQuizMode::ContextSentence);
    let attempts =
        || get_recent_attempts_for_deck(&paths.database_path, "emotions", "proud", 10).unwrap();
    for _ in 0..3 {
        app.next_question();
        wait_for_model(&mut app);
        assert_eq!(app.feedback_kind, FeedbackKind::Error);
        assert!(!app.current_answered);
        assert!(attempts().is_empty());
        app.answer_input = "I am proud of her.".into();
        app.submit_emotion_sentence();
        assert!(!app.is_judging, "invalid scenarios must not be answerable");
    }
    app.next_question();
    wait_for_model(&mut app);
    assert_eq!(app.feedback_kind, FeedbackKind::Neutral);
    for answer in ["", "我为她自豪"] {
        app.answer_input = answer.into();
        app.submit_emotion_sentence();
        assert_eq!(app.feedback_kind, FeedbackKind::Error);
        assert!(!app.is_judging);
    }
    app.answer_input = "She won a prize.".into();
    app.submit_emotion_sentence();
    app.submit_emotion_sentence(); // Pending submissions must not start duplicate requests.
    wait_for_model(&mut app);
    assert_eq!(app.feedback_kind, FeedbackKind::Error);
    assert!(!app.current_answered);
    assert!(attempts().is_empty());
    app.submit_emotion_sentence();
    wait_for_model(&mut app);
    assert_eq!(app.feedback_kind, FeedbackKind::Incorrect);
    assert!(app.current_answered);
    assert!(app.feedback_text.contains("Use the target word"));
    assert_eq!(attempts().len(), 1);
    assert!(!attempts()[0].correct);
    app.submit_emotion_sentence();
    assert_eq!(attempts().len(), 1);

    app.next_question();
    wait_for_model(&mut app);
    assert!(app.answer_input.is_empty());
    app.answer_input = "I am proud of my sister for winning the prize.".into();
    app.submit_emotion_sentence();
    wait_for_model(&mut app);
    assert_eq!(app.feedback_kind, FeedbackKind::Correct);
    assert_eq!(app.feedback_text, "The sentence uses proud naturally.");
    assert!(app.current_answered);
    assert_eq!(attempts().len(), 2);
    assert_eq!(
        attempts().iter().filter(|attempt| attempt.correct).count(),
        1
    );

    app.set_emotion_mode(EmotionQuizMode::WriteDefinition);
    app.next_question();
    assert!(!app.is_judging);
    app.answer_input = "pleased about something you achieved".into();
    app.submit_emotion_definition();
    wait_for_model(&mut app);
    assert_eq!(app.feedback_kind, FeedbackKind::Correct);
    assert_eq!(attempts().len(), 3);
    server.join().unwrap();
}

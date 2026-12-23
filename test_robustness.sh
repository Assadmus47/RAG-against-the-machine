#!/usr/bin/env bash
# Robustness tester for the RAG CLI.
# Run it from the project root:  bash test_robustness.sh
# A test FAILS if the output contains a Python traceback or if it times out.
# Results are printed and saved to robustness_report.txt.

REPORT="robustness_report.txt"
TMP="$(mktemp -d /tmp/rag_robustness.XXXXXX)"
TIMEOUT=180
PASS=0
FAIL=0
FAILED_NAMES=()

export PAGER=cat
: > "$REPORT"

log() { echo "$@" | tee -a "$REPORT"; }

run_test() {
    local name="$1"
    shift
    local out
    out="$(timeout "$TIMEOUT" "$@" 2>&1)"
    local code=$?
    if [ "$code" -eq 124 ]; then
        FAIL=$((FAIL + 1))
        FAILED_NAMES+=("$name")
        log "❌ FAIL (timeout) | $name"
        log "    command: $*"
    elif echo "$out" | grep -q "Traceback (most recent call last)"; then
        FAIL=$((FAIL + 1))
        FAILED_NAMES+=("$name")
        log "❌ FAIL (traceback) | $name"
        log "    command: $*"
        echo "$out" | tail -n 15 | sed 's/^/    | /' | tee -a "$REPORT"
    else
        PASS=$((PASS + 1))
        log "✅ PASS | $name"
        echo "$out" | tail -n 2 | cut -c1-150 | sed 's/^/    > /' | tee -a "$REPORT"
    fi
}

RUN="uv run python -m src"
DOCS_Q="data/datasets/UnansweredQuestions/dataset_docs_public.json"
DOCS_GOLD="data/datasets/AnsweredQuestions/dataset_docs_public.json"
INDEX="data/processed/index.pkl"

# ---------------------------------------------------------------- fixtures
mkdir -p "$TMP/empty_dir" "$TMP/out"
echo "this is not json" > "$TMP/broken.json"
echo "{}" > "$TMP/empty_object.json"
echo "[]" > "$TMP/array.json"
echo '{"rag_questions": []}' > "$TMP/no_questions.json"
echo '{"rag_questions": [{"question": 42}]}' > "$TMP/bad_types.json"
echo '{"rag_questions": [{"question_id": "x1", "question": ""}]}' > "$TMP/empty_question.json"
echo '{"search_results": [], "k": 5}' > "$TMP/no_results.json"
echo '{"search_results": [{"question_id": "q", "question": "lora", "retrieved_sources": [{"file_path": "does/not/exist.md", "first_character_index": 0, "last_character_index": 10}]}], "k": 1}' > "$TMP/missing_source.json"
echo "garbage bytes, not a pickle" > "$TMP/fake_index.pkl"
: > "$TMP/empty_file.pkl"
echo "a file, not a directory" > "$TMP/not_a_dir"
printf '\xff\xfe\x00\x01binary' > "$TMP/binary.json"
LONG_QUERY="$(printf 'lora %.0s' $(seq 1 3000))"

log "===================== RAG robustness tests ====================="
log "Temporary files: $TMP"
log ""

# ---------------------------------------------------------------- general
log "---------- General CLI ----------"
run_test "no command" $RUN
run_test "unknown command" $RUN not_a_command
run_test "help flag" $RUN -- --help
run_test "index help" $RUN index --help

# ---------------------------------------------------------------- index
log ""
log "---------- index ----------"
run_test "index: max_chunk_size 0" $RUN index --max_chunk_size 0
run_test "index: max_chunk_size negative" $RUN index --max_chunk_size -10
run_test "index: max_chunk_size too big (5000)" $RUN index --max_chunk_size 5000
run_test "index: max_chunk_size text" $RUN index --max_chunk_size abc
run_test "index: max_chunk_size float" $RUN index --max_chunk_size 1.5
run_test "index: raw_dir missing" $RUN index --raw_dir "$TMP/does_not_exist" --index_path "$TMP/i1.pkl"
run_test "index: raw_dir empty" $RUN index --raw_dir "$TMP/empty_dir" --index_path "$TMP/i2.pkl"
run_test "index: raw_dir is a file" $RUN index --raw_dir "$TMP/not_a_dir" --index_path "$TMP/i3.pkl"
run_test "index: unwritable index_path" $RUN index --index_path /proc/forbidden/index.pkl
run_test "index: index_path under a file" $RUN index --index_path "$TMP/not_a_dir/index.pkl"
run_test "index: small chunks (100)" $RUN index --max_chunk_size 100 --index_path "$TMP/small.pkl"
run_test "index: normal (rebuild default index)" $RUN index

# ---------------------------------------------------------------- search
log ""
log "---------- search ----------"
run_test "search: normal" $RUN search "how to use lora" --k 5
run_test "search: empty query" $RUN search "" --k 5
run_test "search: spaces only" $RUN search "    " --k 5
run_test "search: no query argument" $RUN search
run_test "search: punctuation only" $RUN search "?!.,;:()[]{}" --k 5
run_test "search: unknown words" $RUN search "xyzqwerty blorpfoo" --k 5
run_test "search: unicode / accents" $RUN search "énergie 模型 🚀 привет" --k 5
run_test "search: very long query" $RUN search "$LONG_QUERY" --k 5
run_test "search: number query" $RUN search 12345 --k 5
run_test "search: k 0" $RUN search "lora" --k 0
run_test "search: k negative" $RUN search "lora" --k -3
run_test "search: k text" $RUN search "lora" --k abc
run_test "search: k float" $RUN search "lora" --k 2.5
run_test "search: k 1" $RUN search "lora" --k 1
run_test "search: k huge (100000)" $RUN search "lora" --k 100000
run_test "search: missing index" $RUN search "lora" --index_path "$TMP/nope.pkl"
run_test "search: fake index file" $RUN search "lora" --index_path "$TMP/fake_index.pkl"
run_test "search: empty index file" $RUN search "lora" --index_path "$TMP/empty_file.pkl"
run_test "search: index path is a directory" $RUN search "lora" --index_path "$TMP/empty_dir"
run_test "search: index is a JSON file" $RUN search "lora" --index_path "$DOCS_Q"

# ---------------------------------------------------------------- search_dataset
log ""
log "---------- search_dataset ----------"
run_test "search_dataset: normal" $RUN search_dataset --dataset_path "$DOCS_Q" --k 5 --save_directory "$TMP/out/sd"
run_test "search_dataset: no arguments" $RUN search_dataset
run_test "search_dataset: missing file" $RUN search_dataset --dataset_path "$TMP/nope.json"
run_test "search_dataset: not JSON" $RUN search_dataset --dataset_path "$TMP/broken.json"
run_test "search_dataset: binary file" $RUN search_dataset --dataset_path "$TMP/binary.json"
run_test "search_dataset: empty object {}" $RUN search_dataset --dataset_path "$TMP/empty_object.json"
run_test "search_dataset: JSON array" $RUN search_dataset --dataset_path "$TMP/array.json"
run_test "search_dataset: wrong types" $RUN search_dataset --dataset_path "$TMP/bad_types.json"
run_test "search_dataset: no questions" $RUN search_dataset --dataset_path "$TMP/no_questions.json" --save_directory "$TMP/out/sd2"
run_test "search_dataset: empty question text" $RUN search_dataset --dataset_path "$TMP/empty_question.json" --save_directory "$TMP/out/sd3"
run_test "search_dataset: README as dataset" $RUN search_dataset --dataset_path README.md
run_test "search_dataset: directory as dataset" $RUN search_dataset --dataset_path "$TMP/empty_dir"
run_test "search_dataset: k 0" $RUN search_dataset --dataset_path "$DOCS_Q" --k 0
run_test "search_dataset: k negative" $RUN search_dataset --dataset_path "$DOCS_Q" --k -1
run_test "search_dataset: k text" $RUN search_dataset --dataset_path "$DOCS_Q" --k abc
run_test "search_dataset: missing index" $RUN search_dataset --dataset_path "$DOCS_Q" --index_path "$TMP/nope.pkl"
run_test "search_dataset: fake index" $RUN search_dataset --dataset_path "$DOCS_Q" --index_path "$TMP/fake_index.pkl"
run_test "search_dataset: save_directory is a file" $RUN search_dataset --dataset_path "$DOCS_Q" --save_directory "$TMP/not_a_dir"
run_test "search_dataset: unwritable save_directory" $RUN search_dataset --dataset_path "$DOCS_Q" --save_directory /proc/forbidden

# ---------------------------------------------------------------- evaluate
log ""
log "---------- evaluate ----------"
run_test "evaluate: normal" $RUN evaluate --student_search_results_path "$TMP/out/sd/dataset_docs_public.json" --dataset_path "$DOCS_GOLD"
run_test "evaluate: no arguments" $RUN evaluate
run_test "evaluate: missing results" $RUN evaluate --student_search_results_path "$TMP/nope.json" --dataset_path "$DOCS_GOLD"
run_test "evaluate: missing dataset" $RUN evaluate --student_search_results_path "$TMP/out/sd/dataset_docs_public.json" --dataset_path "$TMP/nope.json"
run_test "evaluate: broken results JSON" $RUN evaluate --student_search_results_path "$TMP/broken.json" --dataset_path "$DOCS_GOLD"
run_test "evaluate: broken dataset JSON" $RUN evaluate --student_search_results_path "$TMP/out/sd/dataset_docs_public.json" --dataset_path "$TMP/broken.json"
run_test "evaluate: files swapped" $RUN evaluate --student_search_results_path "$DOCS_GOLD" --dataset_path "$TMP/out/sd/dataset_docs_public.json"
run_test "evaluate: empty results" $RUN evaluate --student_search_results_path "$TMP/no_results.json" --dataset_path "$DOCS_GOLD"
run_test "evaluate: dataset without answers" $RUN evaluate --student_search_results_path "$TMP/out/sd/dataset_docs_public.json" --dataset_path "$DOCS_Q"
run_test "evaluate: no questions in dataset" $RUN evaluate --student_search_results_path "$TMP/out/sd/dataset_docs_public.json" --dataset_path "$TMP/no_questions.json"

# ---------------------------------------------------------------- answer (no model load needed)
log ""
log "---------- answer (input errors) ----------"
run_test "answer: empty query" $RUN answer "" --k 5
run_test "answer: spaces only" $RUN answer "   " --k 5
run_test "answer: no query argument" $RUN answer
run_test "answer: k 0" $RUN answer "lora" --k 0
run_test "answer: k text" $RUN answer "lora" --k abc
run_test "answer: missing index" $RUN answer "lora" --index_path "$TMP/nope.pkl"
run_test "answer: fake index" $RUN answer "lora" --index_path "$TMP/fake_index.pkl"

# ---------------------------------------------------------------- answer_dataset (input errors)
log ""
log "---------- answer_dataset (input errors) ----------"
run_test "answer_dataset: no arguments" $RUN answer_dataset
run_test "answer_dataset: missing file" $RUN answer_dataset --student_search_results_path "$TMP/nope.json"
run_test "answer_dataset: not JSON" $RUN answer_dataset --student_search_results_path "$TMP/broken.json"
run_test "answer_dataset: README" $RUN answer_dataset --student_search_results_path README.md
run_test "answer_dataset: question dataset instead of results" $RUN answer_dataset --student_search_results_path "$DOCS_Q"

# ---------------------------------------------------------------- slow tests (load Qwen)
log ""
log "---------- slow tests: these load Qwen (about 1 min each) ----------"
run_test "answer: normal" $RUN answer "What HTTP endpoint is used to dynamically load a LoRA adapter?" --k 3
run_test "answer: unknown words" $RUN answer "xyzqwerty blorpfoo" --k 3
run_test "answer_dataset: empty results" $RUN answer_dataset --student_search_results_path "$TMP/no_results.json" --save_directory "$TMP/out/ad1"
run_test "answer_dataset: source file missing" $RUN answer_dataset --student_search_results_path "$TMP/missing_source.json" --save_directory "$TMP/out/ad2"
run_test "answer_dataset: limit 1" $RUN answer_dataset --student_search_results_path "$TMP/out/sd/dataset_docs_public.json" --save_directory "$TMP/out/ad3" --limit 1
run_test "answer_dataset: unwritable save_directory" $RUN answer_dataset --student_search_results_path "$TMP/no_results.json" --save_directory /proc/forbidden

# ---------------------------------------------------------------- summary
log ""
log "========================== SUMMARY =========================="
log "Passed: $PASS"
log "Failed: $FAIL"
if [ "$FAIL" -gt 0 ]; then
    log "Failed tests:"
    for n in "${FAILED_NAMES[@]}"; do
        log "  - $n"
    done
fi
log "Full report saved to $REPORT"

rm -rf "$TMP"

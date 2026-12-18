package chatmodel

import (
	"strings"
	"testing"
	"unicode/utf8"
)

// These tests exercise the real thinkSplitter used by RunGeneration to split
// a remote generation's decoded stream into reasoning trace + answer. They
// guard the regression where a stray leading "</think>" (caused by sinter's
// remoteRenderChatBody injecting newline-laden empty think blocks) desynced
// the split and leaked reasoning into the answer.

func TestThinkSplit_basic(t *testing.T) {
	sp := newThinkSplitter()
	var streamed strings.Builder
	onAnswer := func(s string) { streamed.WriteString(s) }
	for _, d := range []string{"reasoning part one ", "</think>", "the answer here"} {
		sp.feed(d, onAnswer)
	}
	sp.flush(onAnswer)
	if sp.trace.String() != "reasoning part one " {
		t.Errorf("trace = %q, want %q", sp.trace.String(), "reasoning part one ")
	}
	if streamed.String() != "the answer here" {
		t.Errorf("streamed answer = %q, want %q", streamed.String(), "the answer here")
	}
	if sp.answer.String() != "the answer here" {
		t.Errorf("answer builder = %q, want %q", sp.answer.String(), "the answer here")
	}
}

// TestThinkSplit_strayLeadingClose reproduces the observed bug shape: a
// generation that begins with a stray "</think>" (position 0). The split must
// not lose the answer/tool-call that follows.
func TestThinkSplit_strayLeadingClose(t *testing.T) {
	sp := newThinkSplitter()
	var streamed strings.Builder
	onAnswer := func(s string) { streamed.WriteString(s) }
	sp.feed("</think>\n\n", onAnswer)
	sp.feed("<tool_call>read_file</tool_call>", onAnswer)
	sp.flush(onAnswer)
	if !strings.Contains(sp.answer.String(), "read_file") {
		t.Errorf("answer lost the tool call: %q", sp.answer.String())
	}
}

// TestThinkSplit_markerSplitAcrossDeltas ensures a marker spanning two deltas
// is still detected and routed correctly.
func TestThinkSplit_markerSplitAcrossDeltas(t *testing.T) {
	sp := newThinkSplitter()
	var streamed strings.Builder
	onAnswer := func(s string) { streamed.WriteString(s) }
	sp.feed("reasoning </th", onAnswer)
	sp.feed("ink>answer text", onAnswer)
	sp.flush(onAnswer)
	if sp.trace.String() != "reasoning " {
		t.Errorf("trace = %q, want %q", sp.trace.String(), "reasoning ")
	}
	if streamed.String() != "answer text" {
		t.Errorf("streamed answer = %q, want %q", streamed.String(), "answer text")
	}
}

// TestThinkSplit_reopenBlock ensures a "<think>" re-opened mid-answer routes
// the second trace to the trace builder, not the answer.
func TestThinkSplit_reopenBlock(t *testing.T) {
	sp := newThinkSplitter()
	var streamed strings.Builder
	onAnswer := func(s string) { streamed.WriteString(s) }
	sp.feed("first reasoning", onAnswer)
	sp.feed("</think>", onAnswer)
	sp.feed("answer part one ", onAnswer)
	sp.feed("<think>", onAnswer)
	sp.feed("second reasoning", onAnswer)
	sp.feed("</think>", onAnswer)
	sp.feed("answer part two", onAnswer)
	sp.flush(onAnswer)
	if !strings.Contains(sp.trace.String(), "second reasoning") {
		t.Errorf("re-opened trace not captured: %q", sp.trace.String())
	}
	if strings.Contains(streamed.String(), "second reasoning") {
		t.Errorf("re-opened reasoning leaked into answer: %q", streamed.String())
	}
	if !strings.Contains(streamed.String(), "answer part two") {
		t.Errorf("final answer lost: %q", streamed.String())
	}
}

// TestEmptyAnswerFallback covers the graceful-degradation path for a
// generation whose answer is empty but whose reasoning trace is substantial
// (the model rambled in the trace and never closed </think>). Without the
// fallback, seed's blank-response guard would turn the empty answer into a
// hard error.
func TestEmptyAnswerFallback(t *testing.T) {
	longTrace := strings.Repeat("rambling reasoning line. ", 300) // > 2000 chars

	// Empty answer + substantial trace + tokens generated -> trace tail used.
	got := emptyAnswerFallback("", longTrace, 500)
	if got == "" {
		t.Fatal("fallback returned empty; want trace tail")
	}
	if !strings.Contains(got, "did not finish its answer") {
		t.Errorf("fallback missing note: %q", got[:min(80, len(got))])
	}
	if len(got) > 2100+200 {
		t.Errorf("fallback not bounded to ~trace tail: %d chars", len(got))
	}

	// Non-empty answer -> untouched.
	if got := emptyAnswerFallback("real answer", longTrace, 500); got != "real answer" {
		t.Errorf("non-empty answer modified: %q", got)
	}

	// Empty answer, empty trace -> left empty (honest empty generation).
	if got := emptyAnswerFallback("", "", 500); got != "" {
		t.Errorf("empty+empty should stay empty: %q", got)
	}

	// Empty answer, no tokens generated -> left empty.
	if got := emptyAnswerFallback("", longTrace, 0); got != "" {
		t.Errorf("zero-token generation should stay empty: %q", got)
	}

	// Short trace -> whole trace used (no truncation needed).
	got = emptyAnswerFallback("", "short trace text", 50)
	if !strings.Contains(got, "short trace text") {
		t.Errorf("short trace not included: %q", got)
	}

	// Multi-byte runes: the byte-slice tail must not start mid-rune.
	multiByte := strings.Repeat("éèê àçù ", 500) // > 2000 bytes, multibyte
	got = emptyAnswerFallback("", multiByte, 500)
	body := strings.TrimPrefix(got, "*(the model did not finish its answer — showing the end of its reasoning)*\n\n")
	if !utf8.ValidString(body) {
		t.Errorf("fallback tail is not valid UTF-8: %q", body[:min(40, len(body))])
	}
}

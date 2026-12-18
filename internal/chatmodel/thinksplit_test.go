package chatmodel

import (
	"strings"
	"testing"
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
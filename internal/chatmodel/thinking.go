package chatmodel

import "strings"

// maxThinkingTokens bounds one generation's thinking block. The engine
// closes a block cut at the bound (or cut for looping) and goes on to the
// answer, so the bound only needs to clear legitimate traces.
const maxThinkingTokens = 2048

// segmentMarkers are Inkling 2's per-segment control tokens. In-process
// sinter streams them to onToken around the answer text; they are never
// part of the answer.
var segmentMarkers = map[string]bool{
	"<|message_model|>": true,
	"<|content_text|>":  true,
	"<|end_message|>":   true,
}

// thinkingLoopReporter is the engine surface collapseThinkingLoop needs;
// *llm.Model satisfies it and tests use a fake.
type thinkingLoopReporter interface {
	ThinkingLoop() (span string, copies int, ok bool)
}

// collapseThinkingLoop keeps one copy of the span the engine streamed
// several times before cutting a looping thinking block, so history does
// not replay the loop into later turns.
func collapseThinkingLoop(m thinkingLoopReporter, trace string) string {
	if span, copies, ok := m.ThinkingLoop(); ok && span != "" {
		trace = strings.Replace(trace, strings.Repeat(span, copies), span, 1)
	}
	return trace
}

// StripSegmentMarkers removes Inkling's segment tokens from text that kept
// them for parsing.
func StripSegmentMarkers(s string) string {
	for marker := range segmentMarkers {
		s = strings.ReplaceAll(s, marker, "")
	}
	return s
}

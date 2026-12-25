package provider

// Streaming display filter: shared by the provider (web + REPL paths get
// it via ChatStream) so tool-call markup never reaches the user's screen
// while seed still sees the full text for parsing.

import (
	"strings"

	"github.com/sprout-foundry/sprout-local/internal/mdterm"
	"github.com/sprout-foundry/sprout-local/internal/tools"
)

// toolStreamFilter suppresses tool-call markup from the streamed display
// while the raw text still accumulates for parsing. Without tools enabled
// it is a pass-through. Clean deltas go to both the terminal printer and
// (optionally) seed's stream handler, so the agent's content buffer
// matches what the user saw. Implementation: hold back a tag-sized tail of
// the stream, watch for an opening tag (<tool_call> for the qwen protocol,
// <function name=" for MiniCPM5); once seen, go silent until the matching
// close has passed. Text after the block flows again normally.
type toolStreamFilter struct {
	printer *mdterm.StreamPrinter // terminal display (may be nil)
	onDelta func(string)          // seed stream handler feed (may be nil)
	tools   bool
	tail    string // held-back characters not yet emitted
	inCall  bool   // inside a tool-call block
	// protocol selects the markup pair ("qwen" default, "minicpm5"), or
	// Inkling's segment tokens ("inkling").
	protocol string
	segment  inklingSegment
}

const toolCallTag = "<tool_call>"
const toolCallTagEnd = "</tool_call>"
const miniCPM5CallTag = "<function name=\""
const miniCPM5CallTagEnd = "</function>"
const streamHoldback = len(toolCallTag) + 8 // tag + slack for split spans

// streamTags returns the (open, close) markup pair for the active protocol.
func (f *toolStreamFilter) streamTags() (string, string) {
	if f.protocol == "minicpm5" {
		return miniCPM5CallTag, miniCPM5CallTagEnd
	}
	return toolCallTag, toolCallTagEnd
}

// emit fans a clean delta out to the terminal and the agent's buffer.
func (f *toolStreamFilter) emit(s string) {
	if s == "" {
		return
	}
	if f.printer != nil {
		f.printer.Write(s)
	}
	if f.onDelta != nil {
		f.onDelta(s)
	}
}

func (f *toolStreamFilter) write(delta string) {
	if !f.tools {
		f.emit(delta)
		return
	}
	if f.protocol == "inkling" {
		f.writeInkling(delta)
		return
	}
	openTag, closeTag := f.streamTags()
	f.tail += delta
	for {
		if f.inCall {
			end := strings.Index(f.tail, closeTag)
			if end < 0 {
				// Keep only a holdback in case the closing tag is split.
				if len(f.tail) > streamHoldback {
					f.tail = f.tail[len(f.tail)-streamHoldback:]
				}
				return
			}
			f.tail = f.tail[end+len(closeTag):]
			f.inCall = false
			continue
		}
		start := strings.Index(f.tail, openTag)
		if start < 0 {
			// No opening tag in the buffer: emit all but the holdback.
			if len(f.tail) > streamHoldback {
				clean := f.tail[:len(f.tail)-streamHoldback]
				f.tail = f.tail[len(f.tail)-streamHoldback:]
				f.emit(clean)
			}
			return
		}
		if start > 0 {
			f.emit(f.tail[:start])
		}
		f.tail = f.tail[start+len(openTag):]
		f.inCall = true
	}
}

// close flushes the held-back tail. If a call block is still open, only
// raw call markup is dropped: any prose in the tail (the model's words
// before it spiraled) still reaches the display, minus a partial "<…"
// tag fragment.
func (f *toolStreamFilter) close() {
	if !f.tools {
		return
	}
	if f.protocol == "inkling" {
		if !strings.HasPrefix(f.tail, "<|") {
			f.emitInkling(f.tail)
		}
		f.tail = ""
		return
	}
	if f.inCall {
		// Inside <tool_call>…: drop markup, but the model may have written
		// prose before the block opened — that already streamed. The tail
		// here is call markup (possibly unterminated); show nothing.
		return
	}
	if f.tail != "" {
		f.emit(f.tail)
		f.tail = ""
	}
}

// inklingSegment is where an Inkling stream is.
type inklingSegment int

const (
	segOutside inklingSegment = iota // before any segment header
	segHeader                        // after <|message_model|>: a tool name or the kind token
	segText                          // after <|content_text|>
	segCall                          // after <|content_invoke_tool_json|>
)

// writeInkling shows text segments and text outside any segment, and hides
// headers and tool-call segments. Deltas arrive re-chunked, so markers are
// found in the buffered text; a trailing "<|" without its "|>" is held back.
func (f *toolStreamFilter) writeInkling(delta string) {
	f.tail += delta
	for {
		i := strings.Index(f.tail, "<|")
		if i < 0 {
			f.emitInkling(f.tail)
			f.tail = ""
			return
		}
		f.emitInkling(f.tail[:i])
		f.tail = f.tail[i:]
		j := strings.Index(f.tail, "|>")
		if j < 0 {
			return
		}
		marker := f.tail[:j+2]
		f.tail = f.tail[j+2:]
		switch marker {
		case tools.InklingMessageModel:
			f.segment = segHeader
		case tools.InklingEndMessage:
			f.segment = segOutside
		case tools.InklingContentText:
			f.segment = segText
		case tools.InklingInvokeToolJSON:
			f.segment = segCall
		default:
			f.emitInkling(marker)
		}
	}
}

func (f *toolStreamFilter) emitInkling(s string) {
	if f.segment == segOutside || f.segment == segText {
		f.emit(s)
	}
}

package repl

import (
	"io"
	"strings"

	"github.com/sprout-foundry/sprout-local/internal/mdterm"
)

// tracePrinter streams a reasoning trace in grey italics ahead of the
// answer. Leading whitespace is dropped and trailing whitespace held back,
// so the block sits tight against the answer that follows.
type tracePrinter struct {
	w       io.Writer
	started bool
	pending string
}

func (t *tracePrinter) Trace(delta string) {
	if !t.started {
		delta = strings.TrimLeft(delta, " \n")
		if delta == "" {
			return
		}
		io.WriteString(t.w, mdterm.AnsiGray+mdterm.AnsiItalic)
		t.started = true
	}
	text := t.pending + delta
	body := strings.TrimRight(text, " \n")
	t.pending = text[len(body):]
	io.WriteString(t.w, body)
}

func (t *tracePrinter) End() {
	if !t.started {
		return
	}
	io.WriteString(t.w, mdterm.AnsiReset+"\n\n")
	t.started, t.pending = false, ""
}

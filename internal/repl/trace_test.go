package repl

import (
	"strings"
	"testing"

	"github.com/sprout-foundry/sprout-local/internal/mdterm"
)

func TestTracePrinter(t *testing.T) {
	var b strings.Builder
	tp := &tracePrinter{w: &b}
	tp.End() // no trace yet: prints nothing
	for _, d := range []string{"\n\n", "first ", "line\n", "\n", "second", "\n\n"} {
		tp.Trace(d)
	}
	tp.End()
	tp.End()
	want := mdterm.AnsiGray + mdterm.AnsiItalic + "first line\n\nsecond" + mdterm.AnsiReset + "\n\n"
	if b.String() != want {
		t.Fatalf("got %q, want %q", b.String(), want)
	}
}

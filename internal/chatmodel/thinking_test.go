package chatmodel

import "testing"

type fakeLoop struct {
	span   string
	copies int
}

func (f fakeLoop) ThinkingLoop() (string, int, bool) {
	return f.span, f.copies, f.span != ""
}

func TestCollapseThinkingLoop(t *testing.T) {
	span := "check the file again. "
	trace := "start. " + span + span + span + span + "\n"
	if got, want := collapseThinkingLoop(fakeLoop{span, 4}, trace), "start. "+span+"\n"; got != want {
		t.Errorf("collapsed = %q, want %q", got, want)
	}
	if got := collapseThinkingLoop(fakeLoop{}, trace); got != trace {
		t.Errorf("no loop: trace changed to %q", got)
	}
}

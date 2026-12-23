package provider

import (
	"testing"

	"github.com/sprout-foundry/seed/core"
)

func call(name, args string) core.ToolCall {
	return core.ToolCall{Type: "function", Function: core.ToolCallFunction{Name: name, Arguments: args}}
}

func TestRenderSeedMessagesKeepsProseAndEveryCall(t *testing.T) {
	msgs := []core.Message{
		{Role: "user", Content: "what is this?"},
		{Role: "assistant", Content: "Let me look.", ToolCalls: []core.ToolCall{
			call("read_file", `{"path":"README.md"}`),
			call("read_file", `{"path":"go.mod"}`),
		}},
		{Role: "tool", Content: "readme body"},
		{Role: "tool", Content: "gomod body"},
	}
	out := renderSeedMessagesFor(msgs, "qwen")
	if len(out) != 3 {
		t.Fatalf("got %d messages, want 3 (user, assistant, one grouped tool turn): %+v", len(out), out)
	}

	wantAssistant := "Let me look.\n\n" +
		"<tool_call>\n<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>\n" +
		"<tool_call>\n<function=read_file>\n<parameter=path>\ngo.mod\n</parameter>\n</function>\n</tool_call>"
	if out[1].Role != "assistant" || out[1].Content != wantAssistant {
		t.Errorf("assistant turn:\n got %q\nwant %q", out[1].Content, wantAssistant)
	}

	wantTool := "<tool_response>\nreadme body\n</tool_response>\n<tool_response>\ngomod body\n</tool_response>"
	if out[2].Role != "user" || out[2].Content != wantTool {
		t.Errorf("tool turn:\n got %q\nwant %q", out[2].Content, wantTool)
	}
}

func TestRenderSeedMessagesCallWithoutProse(t *testing.T) {
	msgs := []core.Message{
		{Role: "assistant", ToolCalls: []core.ToolCall{call("list_dir", `{"path":"."}`)}},
	}
	out := renderSeedMessagesFor(msgs, "qwen")
	want := "<tool_call>\n<function=list_dir>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>"
	if out[0].Content != want {
		t.Errorf("got %q\nwant %q", out[0].Content, want)
	}
}

func TestRenderSeedMessagesStableArgsOrderAndTypes(t *testing.T) {
	msgs := []core.Message{
		{Role: "assistant", ToolCalls: []core.ToolCall{
			call("search", `{"query":"x","path":"internal","max":5,"regex":true}`),
		}},
	}
	want := "<tool_call>\n<function=search>\n" +
		"<parameter=max>\n5\n</parameter>\n" +
		"<parameter=path>\ninternal\n</parameter>\n" +
		"<parameter=query>\nx\n</parameter>\n" +
		"<parameter=regex>\ntrue\n</parameter>\n" +
		"</function>\n</tool_call>"
	for i := 0; i < 20; i++ {
		if got := renderSeedMessagesFor(msgs, "qwen")[0].Content; got != want {
			t.Fatalf("render %d:\n got %q\nwant %q", i, got, want)
		}
	}
}

func TestRenderSeedMessagesSeparatesToolTurnsAcrossAssistant(t *testing.T) {
	msgs := []core.Message{
		{Role: "assistant", ToolCalls: []core.ToolCall{call("list_dir", `{"path":"."}`)}},
		{Role: "tool", Content: "a"},
		{Role: "assistant", ToolCalls: []core.ToolCall{call("list_dir", `{"path":"cmd"}`)}},
		{Role: "tool", Content: "b"},
	}
	out := renderSeedMessagesFor(msgs, "qwen")
	if len(out) != 4 {
		t.Fatalf("got %d messages, want 4: %+v", len(out), out)
	}
	if out[3].Content != "<tool_response>\nb\n</tool_response>" {
		t.Errorf("second tool turn merged across an assistant turn: %q", out[3].Content)
	}
}

func TestRenderSeedMessagesDropsWhitespaceBeforeCall(t *testing.T) {
	msgs := []core.Message{
		{Role: "assistant", Content: "\n\n", ToolCalls: []core.ToolCall{call("list_dir", `{"path":"."}`)}},
	}
	got := renderSeedMessagesFor(msgs, "qwen")[0].Content
	if got[:11] != "<tool_call>" {
		t.Errorf("whitespace-only prose kept before the call: %q", got)
	}
}

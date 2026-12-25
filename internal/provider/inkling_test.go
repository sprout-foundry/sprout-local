package provider

import (
	"strings"
	"testing"

	"github.com/sprout-foundry/seed/core"

	"github.com/sprout-foundry/sprout-local/internal/tools"
)

func TestInklingStreamFilterShowsOnlyText(t *testing.T) {
	var got strings.Builder
	f := &toolStreamFilter{tools: true, protocol: "inkling", onDelta: func(s string) { got.WriteString(s) }}
	stream := tools.InklingMessageModel + "read_file" + tools.InklingInvokeToolJSON + `{"name":"read_file","args":{}}` +
		tools.InklingMessageModel + tools.InklingContentText + "Done reading."
	for i := 0; i < len(stream); i += 5 { // re-chunked, splitting markers
		f.write(stream[i:min(i+5, len(stream))])
	}
	f.close()
	if got.String() != "Done reading." {
		t.Errorf("displayed %q", got.String())
	}
}

func TestRenderInklingMessagesNamesResultsByLatestCall(t *testing.T) {
	call := func(name string) core.Message {
		return core.Message{Role: "assistant", Content: "calling", ToolCalls: []core.ToolCall{{
			ID: "call_0", Function: core.ToolCallFunction{Name: name, Arguments: "{}"},
		}}}
	}
	out := renderInklingMessages([]core.Message{
		{Role: "user", Content: "go"},
		call("list_dir"),
		{Role: "tool", ToolCallID: "call_0", Content: "a.go"},
		call("read_file"),
		{Role: "tool", ToolCallID: "call_0", Content: "package a"},
	})
	if out[2].Name != "list_dir" || out[4].Name != "read_file" {
		t.Errorf("tool names = %q, %q", out[2].Name, out[4].Name)
	}
	if out[1].Content != "" || len(out[1].ToolCalls) != 1 {
		t.Errorf("assistant call turn = %+v", out[1])
	}
}

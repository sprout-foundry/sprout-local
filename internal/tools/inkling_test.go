package tools

import (
	"os"
	"path/filepath"
	"testing"
)

func TestExtractInklingCalls(t *testing.T) {
	text := InklingMessageModel + "read_file" + InklingInvokeToolJSON +
		`{"name":"read_file","args":{"path":"main.go","limit":40}}` + InklingEndMessage +
		InklingMessageModel + "list_dir" + InklingInvokeToolJSON + `{"name":"list_dir","args":{}}` +
		InklingMessageModel + InklingContentText + "Reading both." + InklingEndMessage
	prose, calls := extractInklingCalls(text)
	if prose != "Reading both." {
		t.Errorf("prose = %q", prose)
	}
	if len(calls) != 2 || calls[0].Name != "read_file" || calls[1].Name != "list_dir" {
		t.Fatalf("calls = %+v", calls)
	}
	if calls[0].Args["path"] != "main.go" || calls[0].Args["limit"] != "40" {
		t.Errorf("args = %v", calls[0].Args)
	}
}

func TestExtractInklingCallsKeepsUnparsedTurn(t *testing.T) {
	text := InklingMessageModel + "read_file" + InklingInvokeToolJSON + `{"name":"read_file","args":{"pa`
	if prose, calls := extractInklingCalls(text); len(calls) != 0 || prose != text {
		t.Errorf("got %q, %+v; want the raw turn and no calls", prose, calls)
	}
	cut := InklingMessageModel + "a" + InklingInvokeToolJSON + `{"name":"a","args":{}}` + InklingEndMessage + text
	if prose, calls := extractInklingCalls(cut); len(calls) != 1 || prose != "" {
		t.Errorf("got %q, %+v; want one call and the cut call dropped", prose, calls)
	}
}

func TestInklingProtocolDetection(t *testing.T) {
	for _, modelType := range []string{"inkling2_loop", "inkling2_loop_text"} {
		d := t.TempDir()
		cfg := `{"model_type": "` + modelType + `"}`
		if err := os.WriteFile(filepath.Join(d, "config.json"), []byte(cfg), 0o644); err != nil {
			t.Fatal(err)
		}
		if got := ToolProtocolForModelDir(d); got != "inkling" {
			t.Errorf("%s: protocol = %q, want inkling", modelType, got)
		}
	}
	if got, _ := ExtractToolCallsFor("plain answer", "inkling"); got != "plain answer" {
		t.Errorf("plain text = %q", got)
	}
}

package tools

import (
	"encoding/json"
	"strings"
)

// Inkling 2 emits a turn as <|message_model|>-led segments, each closed by
// <|end_message|>:
//
//	<|message_model|>NAME<|content_invoke_tool_json|>{"name":NAME,"args":{…}}<|end_message|>
//	<|message_model|><|content_text|>prose<|end_message|>
//
// The engine routes the <|content_thinking|> segment to the reasoning trace,
// so the text holds only calls and prose. Its template declares the tools
// itself, so this protocol has no prompt block.
const (
	InklingMessageModel   = "<|message_model|>"
	InklingEndMessage     = "<|end_message|>"
	InklingContentText    = "<|content_text|>"
	InklingInvokeToolJSON = "<|content_invoke_tool_json|>"
)

// inklingArchPrefix starts the config.json model_type of Inkling 2 builds:
// "inkling2_loop" for the multimodal export, "inkling2_loop_text" for text.
const inklingArchPrefix = "inkling2"

// extractInklingCalls splits a generated Inkling turn into its prose and
// tool calls. A call whose JSON body does not parse stays in the prose when
// nothing else parsed, so the caller sees what the model wrote; when some
// calls parsed, it is a call the output budget cut off and is dropped.
func extractInklingCalls(text string) (string, []ParsedToolCall) {
	var (
		calls   []ParsedToolCall
		prose   strings.Builder
		partial bool
	)
	rest := text
	if i := strings.Index(rest, InklingMessageModel); i > 0 {
		prose.WriteString(rest[:i])
	}
	for {
		i := strings.Index(rest, InklingMessageModel)
		if i < 0 {
			break
		}
		rest = rest[i+len(InklingMessageModel):]
		// A segment ends at <|end_message|>, or at the next header when the
		// model omits the closer between back-to-back calls.
		end := strings.Index(rest, InklingEndMessage)
		if next := strings.Index(rest, InklingMessageModel); next >= 0 && (end < 0 || next < end) {
			end = next
		}
		seg := rest
		switch {
		case end < 0:
			rest = ""
		case strings.HasPrefix(rest[end:], InklingEndMessage):
			seg, rest = rest[:end], rest[end+len(InklingEndMessage):]
		default:
			seg, rest = rest[:end], rest[end:]
		}
		if j := strings.Index(seg, InklingInvokeToolJSON); j >= 0 {
			if call, ok := parseInklingInvoke(seg[j+len(InklingInvokeToolJSON):]); ok {
				calls = append(calls, call)
			} else {
				partial = true
			}
			continue
		}
		if k := strings.Index(seg, InklingContentText); k >= 0 {
			seg = seg[k+len(InklingContentText):]
		}
		prose.WriteString(seg)
	}
	if len(calls) == 0 && partial {
		return text, nil
	}
	if len(calls) == 0 && prose.Len() == 0 {
		return text, nil
	}
	return strings.TrimSpace(prose.String()), calls
}

// parseInklingInvoke decodes an invoke_tool_json body, {"name":…,"args":{…}}.
// String arguments pass through as-is; other JSON values keep their JSON
// text, as the qwen markup renders them.
func parseInklingInvoke(body string) (ParsedToolCall, bool) {
	var v struct {
		Name string                     `json:"name"`
		Args map[string]json.RawMessage `json:"args"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(body)), &v); err != nil || v.Name == "" {
		return ParsedToolCall{}, false
	}
	args := make(map[string]string, len(v.Args))
	for k, raw := range v.Args {
		var s string
		if err := json.Unmarshal(raw, &s); err == nil {
			args[k] = s
		} else {
			args[k] = string(raw)
		}
	}
	return ParsedToolCall{Name: v.Name, Args: args}, true
}

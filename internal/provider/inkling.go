package provider

import (
	"encoding/json"

	"github.com/sprout-foundry/seed/core"
	"github.com/sprout-foundry/sinter/llm"
)

// inklingToolSpecs converts seed's tool list to the engine's ToolSpec, which
// the Inkling template serializes into its tool_declare segment.
func inklingToolSpecs(seedTools []core.Tool) []llm.ToolSpec {
	out := make([]llm.ToolSpec, 0, len(seedTools))
	for _, t := range seedTools {
		spec := llm.ToolSpec{Type: t.Type, Name: t.Function.Name, Description: t.Function.Description}
		if spec.Type == "" {
			spec.Type = "function"
		}
		if t.Function.Parameters != nil {
			if raw, err := json.Marshal(t.Function.Parameters); err == nil {
				spec.Parameters = raw
			}
		}
		out = append(out, spec)
	}
	return out
}

// renderInklingMessages converts seed messages for the Inkling template,
// which renders tool calls and results from structured fields. Each tool
// result is named from the latest preceding call with its ID, so IDs that
// repeat across turns still resolve to the right function.
func renderInklingMessages(msgs []core.Message) []llm.ChatMessage {
	out := make([]llm.ChatMessage, 0, len(msgs))
	callNames := map[string]string{}
	for _, m := range msgs {
		msg := llm.ChatMessage{Role: m.Role, Content: m.Content, ReasoningContent: m.ReasoningContent}
		switch m.Role {
		case "assistant":
			for _, tc := range m.ToolCalls {
				callNames[tc.ID] = tc.Function.Name
				msg.ToolCalls = append(msg.ToolCalls, llm.ToolCall{ID: tc.ID, Name: tc.Function.Name, Args: tc.Function.Arguments})
			}
			if len(m.ToolCalls) > 0 {
				// The template rebuilds each invoke segment from ToolCalls;
				// replaying the prose would add a stray text block.
				msg.Content = ""
			}
		case "tool":
			msg.ReasoningContent = ""
			msg.ToolCallID = m.ToolCallID
			msg.Name = callNames[m.ToolCallID]
		}
		out = append(out, msg)
	}
	return out
}

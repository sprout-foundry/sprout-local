package chatmodel

import "testing"

func TestTurnMetricsCountsOnlyProcessedPromptTokens(t *testing.T) {
	m := TurnMetrics{PromptTokens: 1238, CachedTokens: 1216, PromptMs: 500, GenTokens: 40, GenMs: 4500, ContextUsed: 1278, ContextSize: 65536}
	if got := m.PP(); got != 44 {
		t.Fatalf("PP = %v, want 44 (22 processed tokens in 0.5s)", got)
	}
	if got, want := m.String(), "pp 44.0 t/s · cache 1216/1238 · 40 tok · 10.0 t/s · ctx 1278/65536"; got != want {
		t.Fatalf("String = %q, want %q", got, want)
	}

	cold := TurnMetrics{PromptTokens: 100, PromptMs: 1000, GenTokens: 1, GenMs: 2000, ContextSize: 10}
	if got, want := cold.String(), "pp 100.0 t/s · 1 tok · 1.0 t/s · ctx 0/10"; got != want {
		t.Fatalf("String without cache = %q, want %q", got, want)
	}

	if sum := addMetrics(m, m); sum.CachedTokens != 2432 {
		t.Fatalf("addMetrics CachedTokens = %d, want 2432", sum.CachedTokens)
	}
}

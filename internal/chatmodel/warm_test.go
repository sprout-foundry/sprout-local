package chatmodel

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestWarmPrefixRemotePostsNoPredict(t *testing.T) {
	var got struct {
		Prompt      string `json:"prompt"`
		NPredict    int    `json:"n_predict"`
		CachePrompt bool   `json:"cache_prompt"`
		Stream      bool   `json:"stream"`
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/completion" {
			http.NotFound(w, r)
			return
		}
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Errorf("decode request: %v", err)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"content":"","timings":{"cache_n":0}}`))
	}))
	defer srv.Close()
	t.Setenv("SINTER_NO_REMOTE", "")
	t.Setenv("SINTER_LLM_URL", srv.URL)

	const prefix = "<|im_start|>system\nhi<|im_end|>\n"
	if err := WarmPrefix(nil, prefix); err != nil {
		t.Fatalf("WarmPrefix: %v", err)
	}
	if got.Prompt != prefix {
		t.Errorf("prompt = %q, want %q", got.Prompt, prefix)
	}
	if got.NPredict != 0 {
		t.Errorf("n_predict = %d, want 0", got.NPredict)
	}
	if !got.CachePrompt || got.Stream {
		t.Errorf("cache_prompt=%v stream=%v, want true/false", got.CachePrompt, got.Stream)
	}
}

func TestTPSExcludesPrefill(t *testing.T) {
	// Decode window is 13900-11500 = 2400ms, so ~17.1 tok/s rather than
	// 41/13900 = 2.9 tok/s including prefill.
	m := TurnMetrics{PromptTokens: 1000, PromptMs: 11500, GenTokens: 41, GenMs: 13900}
	if got := m.TPS(); got < 16.5 || got > 17.6 {
		t.Errorf("TPS() = %.1f, want ~17.1", got)
	}
	// No prompt timing: fall back to the whole generation window.
	m2 := TurnMetrics{GenTokens: 10, GenMs: 2000}
	if got := m2.TPS(); got != 5 {
		t.Errorf("TPS() fallback = %.1f, want 5", got)
	}
}

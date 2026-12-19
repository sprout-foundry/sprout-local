package chatmodel

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/sprout-foundry/sinter/llm"
)

// WarmPrefix prefills a static prompt prefix in the inference backend so a
// conversation's first turn delta-prefills instead of paying the full cost.
// The in-process path uses sinter's KV prefix slots. The remote (llama.cpp
// server) path posts the prefix with n_predict 0, which processes it into the
// server's prompt cache without generating tokens (sinter's
// WarmSystemPrefix is a no-op on the remote path).
func WarmPrefix(m *llm.Model, prefix string) error {
	if !llm.RemoteInferenceActive() {
		if m == nil {
			return nil
		}
		return m.WarmSystemPrefix(prefix)
	}
	return warmRemotePrefix(prefix)
}

func warmRemotePrefix(prefix string) error {
	base := llm.RemoteServerURL()
	if base == "" || strings.TrimSpace(prefix) == "" {
		return nil
	}
	body, err := json.Marshal(map[string]any{
		"prompt":       prefix,
		"n_predict":    0,
		"temperature":  0,
		"stream":       false,
		"cache_prompt": true,
	})
	if err != nil {
		return err
	}
	req, err := http.NewRequest(http.MethodPost, strings.TrimRight(base, "/")+"/completion", bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	client := &http.Client{Timeout: 5 * time.Minute}
	resp, err := client.Do(req)
	if err != nil {
		return fmt.Errorf("warm: %w", err)
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, resp.Body)
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("warm: server returned %s", resp.Status)
	}
	return nil
}

package paths

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

// TestMain forces the in-process (non-remote) inference path for the whole
// package. These tests build fake MLX model dirs and assert MLX resolution;
// on a box with a live llama.cpp server (or Snapdragon X hardware)
// RemoteInferenceActive would otherwise flip ResolveModelDir to the
// GGUF/server branch and the MLX-dir assertions would fail. SINTER_NO_REMOTE
// is the documented escape hatch sinter honors to force in-process
// inference.
func TestMain(m *testing.M) {
	os.Setenv("SINTER_NO_REMOTE", "1")
	os.Exit(m.Run())
}

// makeFakeModelDir creates a directory that passes IsModelDir (config.json
// + tokenizer.json + a *.safetensors file). Returns the dir path.
func makeFakeModelDir(t *testing.T, root, name string) string {
	t.Helper()
	dir := filepath.Join(root, name)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, f := range []string{"config.json", "tokenizer.json", "model.safetensors"} {
		if err := os.WriteFile(filepath.Join(dir, f), []byte("{}"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// TestResolveModelDirEnvOrder covers the model-dir override precedence:
// SPROUT_LOCAL_MODEL_DIR beats legacy LOCAL_MODEL_DIR, and both beat the
// scanned models root; with neither set the best installed model wins.
func TestResolveModelDirEnvOrder(t *testing.T) {
	root := t.TempDir()
	rootTuned := makeFakeModelDir(t, root, preferredModelName)
	alpha := makeFakeModelDir(t, root, "alpha-1b")
	t.Setenv("SPROUT_LOCAL_MODELS_ROOT", root)
	t.Setenv("SPROUT_LOCAL_STATE_ROOT", t.TempDir())

	// SPROUT_LOCAL_MODEL_DIR wins over both the legacy var and the root.
	t.Setenv("SPROUT_LOCAL_MODEL_DIR", alpha)
	t.Setenv("LOCAL_MODEL_DIR", rootTuned)
	if got := ResolveModelDir(); got != alpha {
		t.Errorf("SPROUT_LOCAL_MODEL_DIR lost: got %q, want %q", got, alpha)
	}
	// Legacy LOCAL_MODEL_DIR alone is still honored.
	t.Setenv("SPROUT_LOCAL_MODEL_DIR", "")
	t.Setenv("LOCAL_MODEL_DIR", rootTuned)
	if got := ResolveModelDir(); got != rootTuned {
		t.Errorf("legacy LOCAL_MODEL_DIR: got %q, want %q", got, rootTuned)
	}
	// Neither set: best installed model from the root (tuned preferred).
	t.Setenv("LOCAL_MODEL_DIR", "")
	if got := ResolveModelDir(); got != rootTuned {
		t.Errorf("scanned root: got %q, want %q", got, rootTuned)
	}
}

// TestResolveModelDirPrefersServedRemoteModel: with a llama.cpp server up,
// the server's served model wins over the on-disk preferred default.
func TestResolveModelDirPrefersServedRemoteModel(t *testing.T) {
	t.Setenv("SINTER_NO_REMOTE", "")
	root := t.TempDir()
	gguf := filepath.Join(root, "Served-9B-Q4_K_M.gguf")
	if err := os.WriteFile(gguf, []byte("GGUF"), 0o644); err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			w.WriteHeader(http.StatusOK)
		case "/props":
			_, _ = w.Write([]byte(`{"model_path":"` + gguf + `"}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	t.Setenv("SINTER_LLM_URL", srv.URL)
	t.Setenv("SPROUT_LOCAL_MODEL_DIR", "")
	t.Setenv("LOCAL_MODEL_DIR", "")
	t.Setenv("SPROUT_LOCAL_STATE_ROOT", t.TempDir())
	t.Setenv(SharedModelRootsEnv, t.TempDir())

	if got := ResolveModelDir(); got != gguf {
		t.Errorf("ResolveModelDir() = %q, want served %q", got, gguf)
	}
}

// TestBestInstalledModel covers the models-root selection: the tuned 4B
// export is preferred, the alphabetically-first model dir is the fallback,
// and a missing or empty root yields "" (chatmodel's backend probe turns
// that into the actionable error).
func TestBestInstalledModel(t *testing.T) {
	t.Setenv("SPROUT_LOCAL_STATE_ROOT", t.TempDir())
	t.Setenv("SPROUT_LOCAL_MODEL_DIR", "")
	t.Setenv("LOCAL_MODEL_DIR", "")
	// Isolate from the real shared roots (~/.cache etc.) so the "empty"
	// and "missing" cases below actually see no models.
	t.Setenv(SharedModelRootsEnv, t.TempDir())

	// Tuned export preferred over alphabetically-earlier models.
	root := t.TempDir()
	makeFakeModelDir(t, root, "alpha-1b")
	tuned := makeFakeModelDir(t, root, preferredModelName)
	t.Setenv("SPROUT_LOCAL_MODELS_ROOT", root)
	if got := BestInstalledModel(); got != tuned {
		t.Errorf("preferred: got %q, want %q", got, tuned)
	}

	// No tuned export: alphabetically-first model dir (non-model dirs skipped).
	root2 := t.TempDir()
	beta := makeFakeModelDir(t, root2, "beta-2b")
	makeFakeModelDir(t, root2, "gamma-1b")
	os.MkdirAll(filepath.Join(root2, "not-a-model"), 0o755)
	t.Setenv("SPROUT_LOCAL_MODELS_ROOT", root2)
	if got := BestInstalledModel(); got != beta {
		t.Errorf("alphabetical: got %q, want %q", got, beta)
	}

	// Empty root: no model dirs at all.
	root3 := t.TempDir()
	os.MkdirAll(filepath.Join(root3, "empty-dir"), 0o755)
	t.Setenv("SPROUT_LOCAL_MODELS_ROOT", root3)
	if got := BestInstalledModel(); got != "" {
		t.Errorf("empty root: got %q, want empty", got)
	}

	// Missing root: unreadable, same result.
	t.Setenv("SPROUT_LOCAL_MODELS_ROOT", filepath.Join(t.TempDir(), "does-not-exist"))
	if got := BestInstalledModel(); got != "" {
		t.Errorf("missing root: got %q, want empty", got)
	}
}

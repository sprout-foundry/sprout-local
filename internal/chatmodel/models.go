package chatmodel

// Model listing and name→directory resolution shared by the web UI and
// the OpenAI-compatible API server: both surfaces expose "installed
// models by name" and accept a name or absolute path per request.
//
// The listing is architecture-aware: when a llama.cpp server owns
// inference (RemoteInferenceActive), the servable models are the GGUF
// files under the launcher's roots — MLX-format directories are invisible
// (the server cannot load them). Otherwise the MLX model directories are
// the listing. This keeps a Snapdragon box from offering mlx-community
// dirs it can never run, and a Mac from offering GGUFs mlx-lm can't load.

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/sprout-foundry/sinter/llm"

	"github.com/sprout-foundry/sprout-local/internal/paths"
)

// AvailableModels lists the models this machine can actually run, by name,
// sorted and de-duplicated. A pinned SPROUT_LOCAL_MODEL_DIR means no
// listing: the process has exactly one model.
//
// Remote inference (llama.cpp server): GGUF basenames under the
// launcher's model roots. In-process: MLX-format model directories across
// every aggregated model root.
func AvailableModels() []string {
	if _, pinned := paths.ModelDirEnv(); pinned != "" {
		return nil // pinned: no listing
	}
	if llm.RemoteInferenceActive() {
		return paths.ListGGUFs()
	}
	seen := map[string]bool{}
	var names []string
	for _, root := range paths.ModelRoots() {
		entries, err := os.ReadDir(root)
		if err != nil {
			continue
		}
		for _, e := range entries {
			if !e.IsDir() || seen[e.Name()] {
				continue
			}
			if paths.IsModelDir(filepath.Join(root, e.Name())) {
				seen[e.Name()] = true
				names = append(names, e.Name())
			}
		}
	}
	sort.Strings(names)
	return names
}

// ResolveModelName maps a UI/API model name to a model path. Bare names
// resolve against the architecture-appropriate set (GGUF files under the
// launcher's roots when a server owns inference, MLX model directories
// otherwise); absolute paths pass through when they exist. Empty name →
// the process default (paths.ResolveModelDir).
func ResolveModelName(name string) (string, error) {
	name = strings.TrimSpace(name)
	if name == "" {
		dir := paths.ResolveModelDir()
		if dir == "" {
			return "", fmt.Errorf("no model configured (set SPROUT_LOCAL_MODEL_DIR or -m)")
		}
		return dir, nil
	}
	if filepath.IsAbs(name) {
		if _, err := os.Stat(name); err == nil {
			return name, nil
		}
		return "", fmt.Errorf("%s does not exist", name)
	}
	if llm.RemoteInferenceActive() {
		if cand := paths.FindGGUF(name); cand != "" {
			return cand, nil
		}
		return "", fmt.Errorf("model %q not found under the GGUF roots (%s) — the server serves GGUF files only", name, strings.Join(paths.GGUFRoots(), ", "))
	}
	if cand := paths.FindModelDir(name); cand != "" {
		return cand, nil
	}
	return "", fmt.Errorf("model %q not found under any model root (%s)", name, strings.Join(paths.ModelRoots(), ", "))
}

package paths

// ---------------------------------------------------------------------------
// paths — sprout-local's on-disk state layout.
//
// All per-user state lives under the state root: SPROUT_LOCAL_STATE_ROOT,
// or ~/.sprout-local when unset. Sub-locations derive from it unless they
// have their own override:
//
//	sessions     <stateRoot>/sessions   (session logs + raw dumps)
//	conversations <stateRoot>/conversations (legacy ~/.chatllm compat,
//	                                  resolved in the conversations package)
//	skills       <stateRoot>/skills     (SPROUT_LOCAL_SKILLS_DIR override,
//	                                  legacy ~/.chatllm compat)
//	models       <stateRoot>/models     (SPROUT_LOCAL_MODELS_ROOT override)
// ---------------------------------------------------------------------------

import (
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// HomeDir returns the user's home directory, or "" when it cannot be
// resolved.
func HomeDir() string {
	h, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	return h
}

// StateRoot is sprout-local's per-user state directory:
// SPROUT_LOCAL_STATE_ROOT, or ~/.sprout-local when unset.
func StateRoot() string {
	if root := os.Getenv("SPROUT_LOCAL_STATE_ROOT"); root != "" {
		return root
	}
	h := HomeDir()
	if h == "" {
		return ""
	}
	return filepath.Join(h, ".sprout-local")
}

// SessionsDir is the session-log directory (<StateRoot>/sessions).
// "" when no home directory can be resolved.
func SessionsDir() string {
	root := StateRoot()
	if root == "" {
		return ""
	}
	return filepath.Join(root, "sessions")
}

// DirExists reports whether dir exists and is a directory.
func DirExists(dir string) bool {
	st, err := os.Stat(dir)
	return err == nil && st.IsDir()
}

// ModelsRoot is the on-device models directory: SPROUT_LOCAL_MODELS_ROOT,
// or <StateRoot>/models (default ~/.sprout-local/models) when unset.
// Models land here from -pull and are listed by /models.
func ModelsRoot() string {
	if root := os.Getenv("SPROUT_LOCAL_MODELS_ROOT"); root != "" {
		return root
	}
	state := StateRoot()
	if state == "" {
		return ""
	}
	return filepath.Join(state, "models")
}

// SharedModelRootsEnv, when set to a colon-separated list, overrides the
// shared model roots entirely (empty entries dropped). It exists so tests
// can point the "other tools" roots at a temp dir and stay isolated from
// the real ~/.cache etc. on the dev machine; a normal install leaves it
// unset and gets the defaults. "none" disables aggregation (own root only).
const SharedModelRootsEnv = "SPROUT_LOCAL_SHARED_MODEL_ROOTS"

// sharedModelRoots are the model directories other Sprout tools populate
// (sinter's examples and e2e scans use the same set). sprout-local used to
// look only at its own ModelsRoot, so models pulled by other tools — or
// placed by hand under ~/.cache/sprout/models — were invisible. Aggregating
// them here means one listing covers every model on the box.
func sharedModelRoots() []string {
	if override, ok := os.LookupEnv(SharedModelRootsEnv); ok {
		var out []string
		for _, p := range filepath.SplitList(override) {
			if p != "" && p != "none" {
				out = append(out, p)
			}
		}
		return out
	}
	h := HomeDir()
	if h == "" {
		return nil
	}
	return []string{
		filepath.Join(h, ".cache", "sprout", "models"),
		filepath.Join(h, ".local", "share", "sprout", "models"),
		filepath.Join(h, ".auto-term", "models"),
	}
}

// ModelRoots returns every directory that may hold a model, in preference
// order: sprout-local's own ModelsRoot first (where -pull writes), then the
// shared roots other Sprout tools use. Duplicates are collapsed, and an
// empty ModelsRoot (no home resolvable) is skipped. This is the set the
// listing, /models, and default-resolution scans walk.
func ModelRoots() []string {
	var roots []string
	seen := map[string]bool{}
	add := func(r string) {
		if r == "" || seen[r] {
			return
		}
		seen[r] = true
		roots = append(roots, r)
	}
	add(ModelsRoot())
	for _, r := range sharedModelRoots() {
		add(r)
	}
	return roots
}

// FindModelDir locates a bare model-directory name across every ModelRoot,
// returning the absolute path of the first match. It returns "" when no root
// contains a directory of that name that looks like a model.
func FindModelDir(name string) string {
	if name == "" {
		return ""
	}
	for _, root := range ModelRoots() {
		cand := filepath.Join(root, name)
		if IsModelDir(cand) {
			return cand
		}
	}
	return ""
}

// GGUFRoots are the directories the llama.cpp launcher (~/dev/snap-x-llm/
// llm.sh) serves GGUF models from: ~/dev/models and its downloads/
// subdir. They sit outside the MLX model roots on purpose — GGUF is the
// server path's format, MLX dirs are the in-process path's.
func GGUFRoots() []string {
	h := HomeDir()
	if h == "" {
		return nil
	}
	base := filepath.Join(h, "dev", "models")
	return []string{base, filepath.Join(base, "downloads")}
}

// ListGGUFs scans GGUFRoots for *.gguf files and returns their basenames,
// sorted, de-duplicated. This is the model set the remote-inference
// (llama.cpp server) path can serve.
func ListGGUFs() []string {
	seen := map[string]bool{}
	var names []string
	for _, root := range GGUFRoots() {
		entries, err := os.ReadDir(root)
		if err != nil {
			continue
		}
		for _, e := range entries {
			if e.IsDir() || seen[e.Name()] {
				continue
			}
			if strings.HasSuffix(strings.ToLower(e.Name()), ".gguf") {
				seen[e.Name()] = true
				names = append(names, e.Name())
			}
		}
	}
	sort.Strings(names)
	return names
}

// FindGGUF maps a reference to a GGUF file path. Accepted refs: an
// absolute (or ~/) path to a .gguf file, a bare basename (matched against
// every GGUFRoot), or an llm.sh short name (lfm3, qwen36, …) which is
// returned as-is for the launcher to resolve. Returns "" when nothing
// matches.
func FindGGUF(ref string) string {
	ref = strings.TrimSpace(ref)
	if ref == "" {
		return ""
	}
	if ref == "~" || strings.HasPrefix(ref, "~/") {
		ref = filepath.Join(HomeDir(), strings.TrimPrefix(strings.TrimPrefix(ref, "~"), "/"))
	}
	if filepath.IsAbs(ref) {
		if IsGGUFFile(ref) {
			return ref
		}
		return ""
	}
	for _, root := range GGUFRoots() {
		cand := filepath.Join(root, ref)
		if IsGGUFFile(cand) {
			return cand
		}
	}
	return ""
}

// SkillsDir is the skills directory: SPROUT_LOCAL_SKILLS_DIR, else
// <StateRoot>/skills (default ~/.sprout-local/skills). Legacy compat:
// when the new directory does not exist but the pre-migration
// ~/.chatllm/skills does, the legacy directory is used.
func SkillsDir() string {
	if dir := os.Getenv("SPROUT_LOCAL_SKILLS_DIR"); dir != "" {
		return dir
	}
	state := StateRoot()
	if state == "" {
		return ""
	}
	newDir := filepath.Join(state, "skills")
	if DirExists(newDir) {
		return newDir
	}
	if legacy := filepath.Join(HomeDir(), ".chatllm", "skills"); DirExists(legacy) {
		return legacy
	}
	return newDir
}

// IsModelDir reports whether dir contains the files sinter needs to load a
// model directly (config + tokenizer + at least one weights file).
func IsModelDir(dir string) bool {
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
		return false
	}
	if _, err := os.Stat(filepath.Join(dir, "tokenizer.json")); err != nil {
		return false
	}
	matches, _ := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	return len(matches) > 0
}

// IsGGUFFile reports whether path is a GGUF weights file (the format the
// llama.cpp server — and with it the Snapdragon X remote-inference path —
// serves). GGUF files live beside the MLX model dirs, typically under
// ~/dev/models.
func IsGGUFFile(path string) bool {
	st, err := os.Stat(path)
	if err != nil || st.IsDir() {
		return false
	}
	return strings.HasSuffix(strings.ToLower(path), ".gguf")
}

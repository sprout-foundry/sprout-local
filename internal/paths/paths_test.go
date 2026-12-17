package paths

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// legacySkillFile writes one good skill into dir and returns its path.
func legacySkillFile(t *testing.T, dir string) {
	t.Helper()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	content := `{"name":"motd","description":"Daily note","command":"/bin/echo","args":["hi"]}`
	if err := os.WriteFile(filepath.Join(dir, "motd.json"), []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestSkillsDirLegacyCompat: the pre-migration ~/.chatllm state root is
// still served when the new directory does not exist yet, and the new
// directory wins once it exists (newer wins over the legacy fallback).
func TestSkillsDirLegacyCompat(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home) // legacy location derives from the user home
	state := t.TempDir()   // new state root, distinct from the home tree
	t.Setenv("SPROUT_LOCAL_STATE_ROOT", state)
	t.Setenv("SPROUT_LOCAL_SKILLS_DIR", "")

	legacy := filepath.Join(home, ".chatllm", "skills")
	legacySkillFile(t, legacy)
	fresh := filepath.Join(state, "skills")

	// New dir absent + legacy present → legacy serves.
	if got := SkillsDir(); got != legacy {
		t.Errorf("SkillsDir = %q, want legacy %q", got, legacy)
	}
	// New dir exists → it wins over the legacy fallback.
	os.MkdirAll(fresh, 0o755)
	if got := SkillsDir(); got != fresh {
		t.Errorf("SkillsDir = %q, want %q", got, fresh)
	}
	// Explicit override beats both.
	override := t.TempDir()
	t.Setenv("SPROUT_LOCAL_SKILLS_DIR", override)
	if got := SkillsDir(); got != override {
		t.Errorf("SkillsDir = %q, want override %q", got, override)
	}
}

// TestModelRootsAggregation: ModelRoots returns sprout-local's own root
// first, then the shared roots (in preference order), deduplicated; and
// FindModelDir locates a model by bare name across the whole aggregated
// set, not just the own root. SPROUT_LOCAL_SHARED_MODEL_ROOTS overrides
// the shared set so the test is isolated from the real home dirs.
func TestModelRootsAggregation(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	state := t.TempDir()
	t.Setenv("SPROUT_LOCAL_STATE_ROOT", state)
	ownRoot := filepath.Join(state, "models")
	shared1 := filepath.Join(home, ".cache", "sprout", "models")
	shared2 := filepath.Join(home, ".auto-term", "models")
	// Point the shared set at the two dirs above (colon-separated).
	t.Setenv(SharedModelRootsEnv, strings.Join([]string{shared1, shared2}, string(os.PathListSeparator)))

	roots := ModelRoots()
	if len(roots) != 3 || roots[0] != ownRoot || roots[1] != shared1 || roots[2] != shared2 {
		t.Fatalf("ModelRoots = %v, want [%s %s %s]", roots, ownRoot, shared1, shared2)
	}

	// A model under a shared root is findable by bare name.
	makeFakeModelDir(t, shared1, "alpha-1b")
	if got := FindModelDir("alpha-1b"); got != filepath.Join(shared1, "alpha-1b") {
		t.Errorf("FindModelDir(shared) = %q, want %q", got, filepath.Join(shared1, "alpha-1b"))
	}
	// A model under the own root is also findable (own root first).
	makeFakeModelDir(t, ownRoot, "beta-2b")
	if got := FindModelDir("beta-2b"); got != filepath.Join(ownRoot, "beta-2b") {
		t.Errorf("FindModelDir(own) = %q, want %q", got, filepath.Join(ownRoot, "beta-2b"))
	}
	// Unknown name yields "".
	if got := FindModelDir("nope"); got != "" {
		t.Errorf("FindModelDir(nope) = %q, want empty", got)
	}

	// "none" disables aggregation: only the own root remains.
	t.Setenv(SharedModelRootsEnv, "none")
	if roots := ModelRoots(); len(roots) != 1 || roots[0] != ownRoot {
		t.Errorf("ModelRoots(none) = %v, want [%s]", roots, ownRoot)
	}
}

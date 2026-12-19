package paths

// ---------------------------------------------------------------------------
// modeldir.go — pure model-directory resolution: the env-var override, the
// models-root scan, and the RAM-aware catalog pick. No model loading or
// cache state — the chatmodel package owns that layer.
// ---------------------------------------------------------------------------

import (
	"log"
	"os"
	"path/filepath"
	"sort"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/llm/catalog"

	"github.com/sprout-foundry/sprout-local/internal/sysinfo"
)

// preferredModelName is the first model picked when scanning the models
// root: the q5 tuned 4B export. Below ~5-bit the 4B tier loses too much
// to follow tool-call format and multi-step instructions reliably; the q5
// tuned export is the smallest quant that stays cogent at this size.
const preferredModelName = "qwen3.5-4b-sprout-tuned-mlx-q5"

// preferredRemoteModel is the default GGUF served on the remote-inference
// (llama.cpp server) path when no SPROUT_LOCAL_MODEL_DIR override is set.
// It is a dense 9B Q4_K_M — a strong general reasoner that fits this box
// with headroom and decodes faster than the 35B MoE. Resolved by basename
// against the GGUF roots; if absent, resolution falls through to the
// existing catalog/scan behavior.
const preferredRemoteModel = "Qwen3.5-9B-Q4_K_M.gguf"

// ModelDirEnv returns the explicit model-directory override:
// SPROUT_LOCAL_MODEL_DIR first, the legacy LOCAL_MODEL_DIR as fallback.
// The variable name that supplied it is returned so error messages can
// point at the right one; ("", "") when neither is set.
func ModelDirEnv() (varName, dir string) {
	if v := os.Getenv("SPROUT_LOCAL_MODEL_DIR"); v != "" {
		return "SPROUT_LOCAL_MODEL_DIR", v
	}
	if v := os.Getenv("LOCAL_MODEL_DIR"); v != "" {
		return "LOCAL_MODEL_DIR", v
	}
	return "", ""
}

// BestInstalledModel scans every ModelRoot for MLX-format model
// directories and returns the best installed one: the tuned 4B export
// when present (preserves the historical default where it lives),
// otherwise the alphabetically-first model dir across the aggregated
// roots. No model anywhere yields "" — the caller surfaces the
// actionable error.
func BestInstalledModel() string {
	var names []string
	// name -> the root it was found under, so the preferred-name hit and
	// the alphabetical fallback both resolve to a concrete directory.
	found := map[string]string{}
	for _, root := range ModelRoots() {
		entries, err := os.ReadDir(root)
		if err != nil {
			continue
		}
		for _, e := range entries {
			if !e.IsDir() {
				continue
			}
			dir := filepath.Join(root, e.Name())
			if !IsModelDir(dir) {
				continue
			}
			if _, dup := found[e.Name()]; dup {
				continue // already seen under a higher-preference root
			}
			found[e.Name()] = dir
			names = append(names, e.Name())
		}
	}
	if preferred, ok := found[preferredModelName]; ok {
		return preferred
	}
	if len(names) == 0 {
		return ""
	}
	sort.Strings(names)
	return found[names[0]]
}

// ResolveModelDir returns the MLX-format model directory for sinter, or
// "" when no model can be found (the caller surfaces the error).
//
// Resolution order:
//  1. SPROUT_LOCAL_MODEL_DIR, or the legacy LOCAL_MODEL_DIR (MLX-format
//     directory: config.json + tokenizer.json + *.safetensors)
//  2. the RAM-aware catalog pick, tried against every ModelRoot in
//     preference order (sprout-local's own root first, then the shared
//     roots other Sprout tools populate). catalog.SelectModelForRAM walks
//     the suggested tier down to smaller ones plus one stretch tier,
//     preferring installed sprout-tuned variants and honoring the memory
//     gate
//  3. the BestInstalledModel scan as a fallback, which also covers
//     manually-added non-catalog model dirs that SelectModelForRAM cannot
//     see
func ResolveModelDir() string {
	if varName, envDir := ModelDirEnv(); envDir != "" {
		// Architecture-aware: on the remote-inference path the server serves
		// GGUF files, so a GGUF path is a valid override; otherwise the
		// override must be an MLX-format model directory.
		if llm.RemoteInferenceActive() {
			if IsGGUFFile(envDir) {
				return envDir
			}
			log.Fatalf("%s=%s is not a GGUF file (the llama.cpp server serves GGUF only)", varName, envDir)
		}
		if IsModelDir(envDir) {
			return envDir
		}
		log.Fatalf("%s=%s does not look like a model directory (need config.json + tokenizer.json + *.safetensors)", varName, envDir)
	}
	// Remote-inference path with no override: the running server is the
	// source of truth — it may serve a different model than the preferred
	// default on disk. Fall back to the preferred GGUF, then the
	// catalog/scan behavior.
	if llm.RemoteInferenceActive() {
		if served := llm.RemoteServedModel(); served != "" && IsGGUFFile(served) {
			return served
		}
		if gguf := FindGGUF(preferredRemoteModel); gguf != "" {
			return gguf
		}
	}
	ram := sysinfo.TotalSystemRAM()
	for _, root := range ModelRoots() {
		if m, err := catalog.SelectModelForRAM(root, ram); err == nil && m != nil {
			if IsModelDir(m.Dir) {
				return m.Dir
			}
		}
	}
	return BestInstalledModel()
}

package repl

// ---------------------------------------------------------------------------
// Slash-command model management:
//
//   /model [ref]   show or switch the active model
//   /models        list installed models (shared models root)
//   /pull [name]   download a catalog model, switch to it, confirm it runs
//
// A ref is a bare directory name under the shared models root, a catalog
// name (mapped to its Dir), or an absolute path. Switching loads the new
// model before the active model is committed, so a failed load changes
// nothing; conversation history is kept across switches (the web UI
// already allows this — sinter's prefix cache is per-model).
// ---------------------------------------------------------------------------

import (
	"bufio"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/llm/catalog"

	"github.com/sprout-foundry/sprout-local/internal/chatmodel"
	"github.com/sprout-foundry/sprout-local/internal/download"
	"github.com/sprout-foundry/sprout-local/internal/mdterm"
	"github.com/sprout-foundry/sprout-local/internal/paths"
	"github.com/sprout-foundry/sprout-local/internal/tools"
)

// currentModelDir returns the active model directory, falling back to the
// process default when no switch has happened yet.
func currentModelDir(active *string) string {
	if active != nil && *active != "" {
		return *active
	}
	return paths.ResolveModelDir()
}

// handleModelCommand shows (no args) or switches (args) the active model.
// With no args it opens the interactive picker (architecture-filtered: GGUF
// files when a llama.cpp server owns inference, MLX dirs otherwise). The
// model is loaded (and over-limit older models evicted) before the switch
// is committed, so a failed load leaves the session unchanged.
func handleModelCommand(ref string, active *string, reader *bufio.Reader) {
	if ref == "" {
		names, current := modelNamesForPicker(currentModelDir(active))
		if len(names) == 0 {
			fmt.Println("No models available on this machine — /pull <name> downloads from the catalog.")
			return
		}
		sel := pickModel(reader, names, current)
		if sel == "" {
			fmt.Println("Cancelled.")
			return
		}
		ref = sel
	}
	dir, err := modelFromRef(ref)
	if err != nil {
		fmt.Printf("%s %v\n", mdterm.AnsiStyle("Error:", mdterm.AnsiRed), err)
		return
	}
	if err := switchModel(dir, active); err != nil {
		fmt.Printf("%s %v\n", mdterm.AnsiStyle("Error:", mdterm.AnsiRed), err)
		return
	}
}

// switchModel commits a model switch. On the remote-inference path the
// llama.cpp server owns inference and loads one model at a time, so the
// switch restarts the server with the new model (llm.SwapServerModel); the
// in-process LoadModelDir then returns a thin remote client for it. On the
// in-process path the model is loaded directly (and over-limit older models
// evicted). A failed switch leaves the session unchanged.
func switchModel(dir string, active *string) error {
	if llm.RemoteInferenceActive() {
		fmt.Printf("Swapping the llama.cpp server to %s (this restarts it, ~30s) …\n", filepath.Base(dir))
		if err := llm.SwapServerModel(dir); err != nil {
			return err
		}
	} else {
		fmt.Printf("Loading %s …\n", filepath.Base(dir))
	}
	if _, err := chatmodel.LoadModelDir(dir); err != nil {
		return err
	}
	evictModels(chatmodel.ResidentLimit(), dir)
	*active = dir
	tools.SetSessionModelProtocol(dir)
	fmt.Printf("Switched to %s — history kept; /new starts fresh.\n", filepath.Base(dir))
	return nil
}

// handlePullCommand downloads a catalog model (exact name or unique
// prefix) and switches to it. With no args it prints the catalog with
// RAM-tier guidance. After switching, a short generated greeting confirms
// the model actually runs before the user commits to a turn.
func handlePullCommand(name string, active *string) {
	if name == "" {
		download.PrintPullList()
		return
	}
	m, err := download.FindCatalogModel(name)
	if err != nil {
		fmt.Printf("%s %v\n", mdterm.AnsiStyle("Error:", mdterm.AnsiRed), err)
		return
	}
	dest, err := download.DownloadModel(chatmodel.CtxBg(), m)
	if err != nil {
		fmt.Printf("%s %v\n", mdterm.AnsiStyle("Error:", mdterm.AnsiRed), err)
		return
	}
	fmt.Printf("Pulled %s → %s\n", m.Name, dest)

	if _, err := chatmodel.LoadModelDir(dest); err != nil {
		fmt.Printf("%s %v\n", mdterm.AnsiStyle("Error:", mdterm.AnsiRed), err)
		return
	}
	evictModels(chatmodel.ResidentLimit(), dest)
	*active = dest
	tools.SetSessionModelProtocol(dest)
	fmt.Printf("Switched to %s.\n", filepath.Base(dest))

	printer := mdterm.StdoutPrinter()
	_, _ = chatmodel.StreamChatModel(chatmodel.CtxBg(), dest, []llm.ChatMessage{
		{Role: "user", Content: "Introduce yourself in one short sentence."},
	}, printer.WriteDelta)
	printer.Close()
	fmt.Println()
}

// modelFromRef resolves a model reference to a loadable model path. The
// resolution is architecture-aware: when a llama.cpp server owns inference
// the reference resolves against the GGUF roots (absolute path, bare
// basename, or an llm.sh short name passed through); otherwise against the
// MLX model roots (absolute/~/ dir, bare dir name, catalog Dir).
func modelFromRef(ref string) (string, error) {
	ref = strings.TrimSpace(ref)
	if ref == "" {
		return "", fmt.Errorf("no model specified")
	}
	if ref == "~" || strings.HasPrefix(ref, "~/") {
		ref = filepath.Join(paths.HomeDir(), strings.TrimPrefix(strings.TrimPrefix(ref, "~"), "/"))
	}
	if llm.RemoteInferenceActive() {
		// Server path: GGUF files (or an llm.sh short name it resolves).
		if cand := paths.FindGGUF(ref); cand != "" {
			return cand, nil
		}
		if filepath.IsAbs(ref) || strings.Contains(ref, "/") {
			return "", fmt.Errorf("%s is not a GGUF file under the GGUF roots (%s)", ref, strings.Join(paths.GGUFRoots(), ", "))
		}
		// Bare token: might be an llm.sh short name (lfm3, qwen36, …).
		// Pass it through — the server swap resolves it. But only accept
		// it if it looks like a known short name, not a typo.
		if isLLMShortName(ref) {
			return ref, nil
		}
		return "", fmt.Errorf("no installed GGUF %q — the server serves GGUF files from %s", ref, strings.Join(paths.GGUFRoots(), ", "))
	}
	if filepath.IsAbs(ref) {
		if paths.IsModelDir(ref) {
			return ref, nil
		}
		return "", fmt.Errorf("%s is not an MLX-format model directory (need config.json + tokenizer.json + *.safetensors)", ref)
	}
	if cand := paths.FindModelDir(ref); cand != "" {
		return cand, nil
	}
	for _, m := range catalog.ModelCatalog {
		if m.Dir == ref {
			return "", fmt.Errorf("%s is in the catalog but not installed — try /pull %s", m.Name, m.Name)
		}
	}
	return "", fmt.Errorf("no installed model %q — /models lists what's available, /pull downloads from the catalog", ref)
}

// llmShortNames are the snap-x-llm llm.sh serve short names (resolve_model
// in ~/dev/snap-x-llm/llm.sh). Kept in sync manually; a miss just means the
// user types the full basename or path instead.
var llmShortNames = map[string]bool{
	"qwen36": true, "35b": true, "lfm3": true, "2b": true, "default": true,
	"qwen4b": true, "q4km": true, "3b": true, "3bl": true, "1b": true, "0.5b": true,
}

func isLLMShortName(ref string) bool { return llmShortNames[ref] }

// availableModelNames lists installed models the architecture-aware way:
// GGUF basenames when a llama.cpp server owns inference, MLX-format
// directories otherwise. The process default is prepended when it lives
// outside the scanned set (e.g. SPROUT_LOCAL_MODEL_DIR pointing elsewhere).
// Sorted; the active default is prepended so it can be listed first.
func availableModelNames() (names []string, def string) {
	if llm.RemoteInferenceActive() {
		names = paths.ListGGUFs()
		sort.Strings(names)
		if served := llm.RemoteServedModel(); served != "" {
			def = filepath.Base(served)
		}
		return names, def
	}
	seen := map[string]bool{}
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
	if dir := paths.ResolveModelDir(); dir != "" {
		def = filepath.Base(dir)
		found := false
		for _, n := range names {
			if n == def {
				found = true
				break
			}
		}
		if !found {
			names = append([]string{def}, names...)
		}
	}
	return names, def
}

// printModelList lists installed models with the session model marked.
// Architecture-aware: GGUF files on the server path, MLX dirs otherwise.
func printModelList(active string) {
	names, def := availableModelNames()
	if active == "" {
		active = paths.ResolveModelDir()
	}
	mark := func(name string) string {
		if active != "" && filepath.Base(active) == name {
			return " *"
		}
		return ""
	}
	if len(names) == 0 {
		if llm.RemoteInferenceActive() {
			fmt.Println("No GGUF models found — place .gguf files under " + strings.Join(paths.GGUFRoots(), " or ") + ".")
		} else {
			fmt.Println("No installed models — /pull <name> downloads from the catalog.")
		}
		return
	}
	if llm.RemoteInferenceActive() {
		fmt.Println("Installed GGUF models (* = served by the llama.cpp server):")
	} else {
		fmt.Println("Installed models (* = this session):")
	}
	for _, n := range names {
		fmt.Printf("  %s%s\n", n, mark(n))
	}
	if def != "" {
		if llm.RemoteInferenceActive() {
			fmt.Printf("Server is serving: %s\n", def)
		} else {
			fmt.Printf("Process default: %s\n", def)
		}
	}
}

// evictModels frees and drops cache entries so at most keep models stay
// resident (kept for the slash-command call sites; the shared cap also
// runs inside LoadModelDir, so every load path is covered).
func evictModels(keep int, recent string) {
	chatmodel.Evict(keep, recent)
}

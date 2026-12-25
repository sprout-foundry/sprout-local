package chatmodel

import (
	"context"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/sprout-foundry/sinter/llm"

	"github.com/sprout-foundry/sprout-local/internal/config"
	"github.com/sprout-foundry/sprout-local/internal/paths"
)

// Per-platform model registrations (sinter blank-imports) live in
// chatmodel_darwin.go and chatmodel_linux_ggml.go. gemma4 and the MLX
// backend are darwin-only, so they must not be imported on Linux.

// ---------------------------------------------------------------------------
// Sinter-native inference
//
// chatllm follows the gmitllm pattern: sinter
// (github.com/sprout-foundry/sinter) runs inference in-process against
// MLX-format model directories. No llama-server, no GGUF files, no HTTP.
//
// Unlike gmitllm (single completion), chatllm streams: the Generate call
// receives an onToken callback and each token ID is decoded with
// DecodeToken for incremental display.
// ---------------------------------------------------------------------------

var (
	modelMu    sync.Mutex
	modelCache = map[string]*llm.Model{}

	// genMu serializes Generate calls across surfaces: sinter runs on
	// one GPU. Non-streaming callers go through SerializeGeneration.
	genMu sync.Mutex

	// modelRecent is the most recently loaded/used model directory; the
	// eviction pass never evicts it.
	modelRecent string
)

// ResidentLimit is how many models may stay resident in the load cache.
// Two keeps instant swaps between a pair; each additional resident model
// pins its weights for the model's lifetime. Override with
// SPROUT_LOCAL_RESIDENT_MODELS (1 = always reload on switch).
func ResidentLimit() int {
	if v := os.Getenv("SPROUT_LOCAL_RESIDENT_MODELS"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 1 {
			return n
		}
	}
	return 2
}

// LoadModelDir loads and caches a sinter model by directory, so switching
// models in the web UI only pays the load cost once per model. The cache
// is capped (evictModels) right here — every surface (REPL, web, OpenAI
// API, warming) funnels through this function, so no caller can leak
// resident models by switching.
func LoadModelDir(dir string) (*llm.Model, error) {
	modelMu.Lock()
	defer modelMu.Unlock()
	if m, ok := modelCache[dir]; ok {
		modelRecent = dir
		return m, nil
	}
	m, err := llm.NewModel(dir)
	if err != nil {
		return nil, fmt.Errorf("sinter failed to load %s: %w", dir, err)
	}
	modelCache[dir] = m
	modelRecent = dir
	log.Printf("sinter: loaded %s", dir)
	evictModelsLocked(ResidentLimit(), dir)
	return m, nil
}

// loadSinterModel lazily loads the default MLX model once per process.
// Returns (nil, nil) when no MLX-format model directory is
// configured/found — the caller surfaces the error to the user.
func loadSinterModel() (*llm.Model, error) {
	dir := paths.ResolveModelDir()
	if dir == "" {
		return nil, nil // no error: just not available
	}
	return LoadModelDir(dir)
}

// StreamChatDir is StreamChat against an explicit model directory (the
// REPL's session model, set by /model or /pull). An empty dir falls back
// to the process default. REPL-only: single-threaded, so it skips the
// GenMu serialization the web UI's StreamChatModel needs.
func StreamChatDir(ctx context.Context, modelDir string, messages []llm.ChatMessage, onDelta func(string)) (string, error) {
	if modelDir == "" {
		return StreamChat(ctx, messages, onDelta)
	}
	m, err := LoadModelDir(modelDir)
	if err != nil {
		return "", err
	}
	return generateChat(ctx, m, messages, onDelta)
}

// StreamChat renders the conversation via the model's chat template and
// streams generated tokens through onDelta as decoded text. The full
// response is also returned (already hygiene-stripped). Streaming is
// raw-text; stripStreamingNoise handles the visible layer only, while the
// returned value is fully cleaned for history/logging.
func StreamChat(ctx context.Context, messages []llm.ChatMessage, onDelta func(string)) (string, error) {
	m, err := loadSinterModel()
	if err != nil {
		return "", err
	}
	if m == nil {
		return "", fmt.Errorf("sinter: no MLX-format model directory configured")
	}
	return generateChat(ctx, m, messages, onDelta)
}

// generateChat runs one streaming completion on a loaded model and applies
// the full hygiene pass to the returned text. Shared by StreamChat
// (process default model) and StreamChatDir (session model).
// TurnMetrics is one generation's llama.cpp-style stats: prompt tokens,
// generation tokens, wall-clock timing, and context usage.
type TurnMetrics struct {
	PromptTokens int    // tokens in the rendered prompt (pp)
	CachedTokens int    // prompt tokens the server reused from its KV cache
	PromptMs     int64  // prefill wall time
	GenTokens    int    // tokens generated
	GenMs        int64  // generation wall time (includes prefill)
	ContextUsed  int    // prompt + generated
	ContextSize  int    // model's window
	GuardReason  string // non-empty when the generation guard stopped it
}

// TPS returns generation tokens per second over the decode window (prefill
// wall time excluded when known); 0 when no time elapsed.
func (t TurnMetrics) TPS() float64 {
	ms := t.GenMs
	if t.PromptMs > 0 && t.PromptMs < ms {
		ms -= t.PromptMs
	}
	if ms <= 0 {
		return 0
	}
	return float64(t.GenTokens) / (float64(ms) / 1000)
}

// PP returns prompt tokens processed per second of prefill; cached tokens
// cost no prefill, so they are left out. 0 when unknown.
func (t TurnMetrics) PP() float64 {
	processed := t.PromptTokens - t.CachedTokens
	if t.PromptMs <= 0 || processed <= 0 {
		return 0
	}
	return float64(processed) / (float64(t.PromptMs) / 1000)
}

// String renders a llama.cpp-style one-liner:
// "pp 3125.0 t/s · cache 512/563 · 49 tok · 29.3 t/s · ctx 563/128000" —
// prompt processing first, then decode. The cache figure appears only
// when the server reports one.
func (t TurnMetrics) String() string {
	var b strings.Builder
	if t.PP() > 0 {
		fmt.Fprintf(&b, "pp %.1f t/s · ", t.PP())
	}
	if t.CachedTokens > 0 {
		fmt.Fprintf(&b, "cache %d/%d · ", t.CachedTokens, t.PromptTokens)
	}
	fmt.Fprintf(&b, "%d tok · %.1f t/s · ctx %d/%d",
		t.GenTokens, t.TPS(), t.ContextUsed, t.ContextSize)
	return b.String()
}

// LastMetrics holds the most recent generation's stats. For multi-step
// tool turns this is the final generation only; turn callers that want
// whole-turn totals accumulate via trackMetrics (see replState.metricsLine
// and the web metrics frame).
var LastMetrics TurnMetrics

// turnMetricsAcc accumulates every generation in the current turn. Reset
// by startTurnMetrics at turn start.
var turnMetricsAcc TurnMetrics
var turnMetricsActive bool

// startTurnMetrics clears the per-turn accumulator.
func StartTurnMetrics() {
	turnMetricsAcc = TurnMetrics{}
	turnMetricsActive = true
}

// trackMetrics folds a finished generation into the per-turn accumulator.
// The web/REPL surfaces read turnMetrics() after the turn.
func trackMetrics(m TurnMetrics) {
	turnMetricsAcc = addMetrics(turnMetricsAcc, m)
	LastMetrics = m
}

// CurrentTurnMetrics returns the accumulated per-turn stats.
func CurrentTurnMetrics() TurnMetrics { return turnMetricsAcc }

// LastReasoning holds the reasoning trace of the most recent generation
// (the <think> block the model emitted before its answer), split out by
// RunGeneration. For multi-step tool turns this is the final generation's
// trace only. Empty when the model answered without thinking.
var LastReasoning string

// reasoningMu guards LastReasoning against concurrent turns (the web UI
// serializes generations, but the REPL and one-shot paths do not share a
// lock).
var reasoningMu sync.Mutex

// ReasoningTrace returns the last generation's reasoning trace.
func ReasoningTrace() string {
	reasoningMu.Lock()
	defer reasoningMu.Unlock()
	return LastReasoning
}

// TurnMetricsActive reports whether metric accumulation is on for this turn.
func TurnMetricsActive() bool { return turnMetricsActive }

// addMetrics sums two metric snapshots (context fields come from b, the
// latest generation's window position).
func addMetrics(a, b TurnMetrics) TurnMetrics {
	return TurnMetrics{
		PromptTokens: a.PromptTokens + b.PromptTokens,
		CachedTokens: a.CachedTokens + b.CachedTokens,
		PromptMs:     a.PromptMs + b.PromptMs,
		GenTokens:    a.GenTokens + b.GenTokens,
		GenMs:        a.GenMs + b.GenMs,
		ContextUsed:  b.ContextUsed,
		ContextSize:  b.ContextSize,
	}
}

// ---------------------------------------------------------------------------
// Generation guard: small models occasionally emit chat-boundary tokens as
// literal text ("<|endoftext|><|im_start|>user…"), hallucinate a fake user
// turn, and then loop until the token budget burns (observed live: a 2000+
// token "Show me where they…" spiral). Sinter's loop only stops on the EOS
// token ID — spelled-out control tokens and repetition don't trip it — so
// chatllm watches the decoded stream and cancels the context itself.
// ---------------------------------------------------------------------------

// leakMarkers are chat-boundary tokens that must never appear in output
// text. Seeing one means the model has left its turn.
var leakMarkers = []string{
	"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|startoftext|>",
}

// genGuard watches a generation's decoded stream and cancels its context
// when the model leaks control tokens or falls into a repeat loop.
type genGuard struct {
	cancel    context.CancelFunc
	buf       strings.Builder
	triggered bool
	reason    string
}

// newGenGuard wraps parent so calling g.trigger cancels the generation.
func newGenGuard(parent context.Context) (context.Context, *genGuard) {
	ctx, cancel := context.WithCancel(parent)
	return ctx, &genGuard{cancel: cancel}
}

// feed ingests one decoded delta and reports whether the guard has
// triggered (cancellation requested). When true, stop emitting deltas.
//
// Cancellation is reserved for unambiguous failures: leaked chat-boundary
// control tokens. Repetition is NOT a cancel — legitimate output (CSS
// blocks, table rows, code idioms, poetry) repeats short spans, and the
// token budget already bounds any loop. Repetitive spirals are instead
// detected post-hoc by IsSpiral and (a) excluded from seed's
// truncated-continue logic via an explicit finish note, (b) reported to
// the user.
func (g *genGuard) feed(delta string) bool {
	if g.triggered {
		return true
	}
	g.buf.WriteString(delta)
	s := g.buf.String()

	for _, m := range leakMarkers {
		if strings.Contains(s, m) {
			g.trigger("control token " + m)
			return true
		}
	}
	return false
}

// IsSpiral reports whether the assistant PROSE (text before any
// <tool_call> block) is dominated by verbatim repetition of a single
// long span — the "Show me where they…" failure mode. Repetition inside
// tool parameters is excluded: generated files legitimately repeat
// idioms (CSS blocks, table rows, error-handling patterns). Used
// post-generation: spiral text is still delivered (the user saw it
// stream) but the reply is annotated so seed treats the turn as final.
func IsSpiral(text string) bool {
	prose := text
	if i := strings.Index(prose, "<tool_call>"); i >= 0 {
		prose = prose[:i]
	}
	const probeLen, minCount = 80, 4
	norm := normalizeForLoopCheck(prose)
	if len(norm) < probeLen*minCount {
		return false
	}

	// Look for repeating patterns throughout the text, not just at the end
	// Check multiple potential probes:
	for i := len(norm) - 2*probeLen; i >= 0; i -= probeLen / 2 {
		if i+probeLen > len(norm) {
			continue
		}
		probe := norm[i : i+probeLen]
		count := strings.Count(norm, probe)
		if count >= minCount {
			covered := count * probeLen
			// Require repeats to dominate the text
			if covered*2 > len(norm) {
				return true
			}
		}
	}
	return false
}

// normalizeForLoopCheck collapses runs of whitespace to single spaces so
// line breaks and indentation don't create false matches.
func normalizeForLoopCheck(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	prevSpace := true
	for _, r := range s {
		if r == ' ' || r == '\t' || r == '\n' || r == '\r' {
			if !prevSpace {
				b.WriteByte(' ')
			}
			prevSpace = true
			continue
		}
		b.WriteRune(r)
		prevSpace = false
	}
	return b.String()
}

func (g *genGuard) trigger(reason string) {
	if g.triggered {
		return
	}
	g.triggered = true
	g.reason = reason
	if g.cancel != nil {
		g.cancel()
	}
	log.Printf("chatllm: stopped generation early (%s)", reason)
}

// text returns the accumulated output with any leaked control-token text
// (and a trailing partial marker) removed.
func (g *genGuard) text() string {
	s := g.buf.String()
	cut := len(s)
	for _, m := range leakMarkers {
		if i := strings.Index(s, m); i >= 0 && i < cut {
			cut = i
		}
	}
	s = s[:cut]
	// Strip a trailing partial marker the model was in the middle of
	// spelling when the guard fired.
	for _, m := range leakMarkers {
		for l := len(m) - 1; l > 0; l-- {
			if strings.HasSuffix(s, m[:l]) {
				s = s[:len(s)-l]
				return s
			}
		}
	}
	return s
}

// IsModelLoaded reports whether dir is resident in the load cache.
func IsModelLoaded(dir string) bool {
	modelMu.Lock()
	defer modelMu.Unlock()
	_, ok := modelCache[dir]
	return ok
}

// ContextWindow returns the model's real context window for dir, in tokens.
// On the remote (llama.cpp server) path this is the server's per-slot n_ctx
// (read from /props), NOT a hardcoded guess — so seed's compaction scheduler
// compacts before the server would truncate. Loads the model if not already
// resident (the load cache makes repeat calls free). Falls back to 0 only if
// the model cannot be loaded at all, letting the caller apply its own default.
func ContextWindow(dir string) int {
	m, err := LoadModelDir(dir)
	if err != nil || m == nil {
		return 0
	}
	return m.ContextLength()
}

// thinkSplitter splits a generation's decoded token stream into the
// reasoning trace and the answer. When the prompt ends with an open
// "<think>" cue (sinter's remote path), generation starts inside the trace
// and the model emits "</think>" when it is done reasoning. In-process
// sinter drops the marker tokens before onToken, so there the stream is
// answer-only and the splitter must start outside the trace. Markers can
// split across deltas, so a marker-sized tail is held back until the next
// delta resolves it. A re-opened "<think>" in the answer flips back to
// trace mode so a second trace is not mislabeled.
type thinkSplitter struct {
	inThink bool
	hold    string
	answer  strings.Builder
	trace   strings.Builder
}

const (
	thinkOpen  = "<think>"
	thinkClose = "</think>"
)

func newThinkSplitter(startInThink bool) *thinkSplitter {
	return &thinkSplitter{inThink: startInThink}
}

// promptOpensThink reports whether a rendered prompt ends with an open
// thinking cue, so generation begins inside the reasoning trace.
func promptOpensThink(rendered string) bool {
	return strings.HasSuffix(strings.TrimRight(rendered, " \n"), thinkOpen)
}

// feed ingests one decoded delta, routing trace text to the trace builder
// and answer text to the answer builder. Answer text is also streamed live
// via onAnswer (mirroring the original per-delta onDelta) so the display
// sees tokens as they are produced, not just at flush. Call flush after the
// stream ends to emit any held-back marker-sized tail.
func (s *thinkSplitter) feed(delta string, onAnswer func(string)) {
	s.hold += delta
	for {
		if s.inThink {
			if i := strings.Index(s.hold, thinkClose); i >= 0 {
				s.writeTrace(s.hold[:i])
				s.hold = s.hold[i+len(thinkClose):]
				s.inThink = false
				continue
			}
			if len(s.hold) > len(thinkClose) {
				safe := len(s.hold) - len(thinkClose)
				s.writeTrace(s.hold[:safe])
				s.hold = s.hold[safe:]
			}
			return
		}
		if i := strings.Index(s.hold, thinkOpen); i >= 0 {
			s.emitAnswer(s.hold[:i], onAnswer)
			s.hold = s.hold[i+len(thinkOpen):]
			s.inThink = true
			continue
		}
		if len(s.hold) > len(thinkOpen) {
			safe := len(s.hold) - len(thinkOpen)
			s.emitAnswer(s.hold[:safe], onAnswer)
			s.hold = s.hold[safe:]
		}
		return
	}
}

func (s *thinkSplitter) writeTrace(text string) {
	s.trace.WriteString(text)
}

// emitAnswer records answer text and streams it live.
func (s *thinkSplitter) emitAnswer(text string, onAnswer func(string)) {
	if text == "" {
		return
	}
	s.answer.WriteString(text)
	if onAnswer != nil {
		onAnswer(text)
	}
}

// flush emits whatever the hold-back is still holding. Trace text goes to
// the trace builder; answer text goes to the answer builder AND is streamed
// via onAnswer (so the live display sees the held-back tail too).
func (s *thinkSplitter) flush(onAnswer func(string)) {
	if s.hold == "" {
		return
	}
	if s.inThink {
		s.writeTrace(s.hold)
	} else {
		s.emitAnswer(s.hold, onAnswer)
	}
}

// RunGeneration is the single generation core every surface goes through
// (REPL via the seed provider, web UI, one-shot). One loop owns the
// cross-cutting concerns that used to be copy-pasted three times: config,
// metrics, the leak/repetition guard, and output hygiene.
//
//	onDelta receives raw decoded deltas as they stream (may be nil).
//	Returns the hygiened text; guard-triggered stops return the clean
//	prefix plus a "…[stopped: <reason>]" note appended by the caller.
func RunGeneration(
	ctx context.Context,
	m *llm.Model,
	rawModelDir string,
	messages []llm.ChatMessage,
	onDelta func(string),
) (text string, metrics TurnMetrics, err error) {
	return RunGenerationWithTrace(ctx, m, rawModelDir, messages, onDelta, nil)
}

// RunGenerationWithTrace is RunGeneration that also streams reasoning-trace
// text to onTrace as it is generated (may be nil).
func RunGenerationWithTrace(
	ctx context.Context,
	m *llm.Model,
	rawModelDir string,
	messages []llm.ChatMessage,
	onDelta func(string),
	onTrace func(string),
) (text string, metrics TurnMetrics, err error) {
	rendered := m.FormatChat(messages)
	if config.Thinking {
		rendered = m.FormatChatThinking(messages, true)
	}
	return RunPrompt(ctx, m, rawModelDir, rendered, false, onDelta, onTrace)
}

// RunPrompt is the generation core on an already rendered prompt.
// keepSegmentMarkers passes Inkling's segment tokens through to the output
// for a caller that parses them (its tool calls live in those segments).
func RunPrompt(
	ctx context.Context,
	m *llm.Model,
	rawModelDir string,
	rendered string,
	keepSegmentMarkers bool,
	onDelta func(string),
	onTrace func(string),
) (text string, metrics TurnMetrics, err error) {
	cfg := llm.DefaultGenerateConfig()
	cfg.MaxTokens = config.MaxTokens
	cfg.Temperature = temperature
	cfg.EnableThinking = config.Thinking
	cfg.ThinkingTokens = false // filter <think>…</think> at the token layer
	cfg.MaxThinkingTokens = maxThinkingTokens
	cfg.RecoverThinking = true

	var trace strings.Builder
	cfg.ReasoningFn = func(chunk string) {
		trace.WriteString(chunk)
		if onTrace != nil && chunk != "" {
			onTrace(chunk)
		}
	}

	gctx, guard := newGenGuard(ctx)
	var genTokens int
	// The trace arrives through ReasoningFn on both paths. The splitter only
	// keeps the remote path's raw thinking text out of the answer; its own
	// trace copy is discarded.
	split := newThinkSplitter(llm.RemoteInferenceActive() && promptOpensThink(rendered))
	onAnswer := func(s string) {
		if s != "" && onDelta != nil {
			onDelta(s)
		}
	}
	start := time.Now()
	genErr := m.Generate(gctx, rendered, cfg, func(id int) {
		genTokens++
		delta := m.DecodeToken(id)
		if !keepSegmentMarkers && segmentMarkers[delta] {
			return
		}
		if guard.feed(delta) {
			return // guard fired: stop emitting; ctx cancel ends the loop
		}
		split.feed(delta, onAnswer)
	})
	// Flush whatever the hold-back is still holding. Answer text is streamed
	// to onDelta like the inline deltas.
	split.flush(onAnswer)
	reasoning := collapseThinkingLoop(m, trace.String())
	reasoningMu.Lock()
	LastReasoning = reasoning
	reasoningMu.Unlock()
	elapsed := time.Since(start)
	// In-process sinter streams thinking only to ReasoningFn, so onToken
	// never counted it; the remote path already did.
	decoded := genTokens
	if !llm.RemoteInferenceActive() && trace.Len() > 0 {
		decoded += len(m.TokenizerEncode(trace.String()))
	}
	metrics = generationMetrics(m, rendered, decoded)
	metrics.GenMs = elapsed.Milliseconds()
	metrics.GuardReason = guard.reason
	trackMetrics(metrics)
	if genErr != nil && !guard.triggered {
		// Real failure (not guard, not cancel): report it.
		if ctx.Err() == nil && !strings.Contains(errString(genErr), "cancel") {
			return "", metrics, fmt.Errorf("sinter generation failed: %w", genErr)
		}
		// Canceled mid-stream: return whatever streamed so callers can
		// keep the partial (REPL prints "(cancelled)" for context).
		return HygieneAll(guard.text()), metrics, genErr
	}

	// The returned text is the answer only (the think block was split off
	// above); the trace is stashed for the reasoning channel. HygieneAll is
	// still applied as a safety net against stray markers.
	guardText := split.answer.String()
	// Empty-answer fallback: a confused small model can ramble in its
	// thinking trace and never close </think>, leaving the answer empty.
	// Returning empty would trip seed's blank-response guard and kill the
	// turn with a confusing error. Degrade gracefully: surface the tail of
	// the trace as the answer so the user gets the model's reasoning
	// instead of a hard failure.
	guardText = emptyAnswerFallback(guardText, reasoning, genTokens)
	text = HygieneAll(guardText)
	if os.Getenv("SPROUT_LOCAL_RAW") == "1" {
		if text == "" && genTokens > 0 {
			// Everything was eaten post-generation: dump the unhygiened
			// stream so it's visible what the model actually produced
			// (thinking-token spirals show up here as empty output).
			dumpRawFull(rawModelDir, guardText, "all-text-removed-by-hygiene")
		} else if text != "" {
			dumpRaw(rawModelDir, text)
		}
	}
	return text, metrics, nil
}

// generationMetrics fills the prompt and context fields of a generation's
// metrics. A llama.cpp server reports its own prompt counts, cache reuse
// included, which also spares a /tokenize round trip for the whole prompt.
func generationMetrics(m *llm.Model, rendered string, genTokens int) TurnMetrics {
	t := TurnMetrics{GenTokens: genTokens, ContextSize: m.ContextLength()}
	if s, ok := m.LastGenerationStats(); ok && s.PromptTokens+s.CachedTokens > 0 {
		t.PromptTokens = s.PromptTokens + s.CachedTokens
		t.CachedTokens = s.CachedTokens
		t.PromptMs = s.PromptMs
	} else {
		t.PromptTokens = len(m.TokenizerEncode(rendered))
		t.PromptMs = m.LastPromptMs()
	}
	t.ContextUsed = t.PromptTokens + genTokens
	return t
}

// emptyAnswerFallback recovers a generation whose answer is empty but whose
// reasoning trace is substantial. Small models asked to re-answer after a
// repetition reminder sometimes ramble in the thinking trace and never emit
// </think>, so the think-split routes everything to the trace and the answer
// comes back blank — which seed's blank-response guard would turn into a hard
// error. When that happens, return the tail of the trace (prefixed with a
// note) instead of an empty string, so the turn degrades gracefully.
//
// It only acts when the answer is empty, a trace exists, and the generation
// actually produced tokens; a genuinely empty generation (no tokens) is left
// empty so seed can report it honestly.
func emptyAnswerFallback(answer, trace string, genTokens int) string {
	if strings.TrimSpace(answer) != "" || genTokens <= 0 {
		return answer
	}
	t := strings.TrimSpace(trace)
	if t == "" {
		return answer
	}
	// A model that never closed  may still have emitted its tool calls
	// inside the trace. Return the trace unprefixed so the provider's
	// tool-call parser can recover the calls — a note prefix would only
	// poison the parse, and truncating would cut the calls off.
	if strings.Contains(t, "<tool_call>") || strings.Contains(t, "<function") {
		return t
	}
	// No tool calls in the trace: a short honest marker beats a 2000-char
	// rambling tail, which seed's repetitive-response guard would flag and
	// turn into a re-answer spiral.
	return "(the model rambled in its reasoning trace and never produced an answer)"
}

// HygieneAll is the full post-generation cleanup pass (mirrors gmitllm):
// Gemma thought-channel spans, Qwen <thinking> blocks, wrapper tags,
// surrounding quote noise.
func HygieneAll(text string) string {
	text = GemmaStripThinking(text)
	text = StripThinkingTag(text)
	text = StripWrapperTag(text)
	return StripOutputNoise(text)
}

// errString safely extracts the message from an error.
func errString(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// evictModelsLocked frees and drops cache entries so at most keep models
// stay resident. Called with modelMu held (from LoadModelDir); the active
// model is never evicted, and beyond that alphabetical order stands in
// for recency — with keep=2 and alternating use of two models this is a
// no-op, which is the common case.
func evictModelsLocked(keep int, recent string) {
	if len(modelCache) <= keep {
		return
	}
	names := make([]string, 0, len(modelCache))
	for n := range modelCache {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		if len(modelCache) <= keep {
			break
		}
		if n == recent {
			continue
		}
		if m := modelCache[n]; m != nil {
			m.Close() // free weights + prefix slots
		}
		delete(modelCache, n)
		log.Printf("chatllm: evicted %s (resident limit %d)", filepath.Base(n), keep)
	}
}

// Evict frees and drops cache entries so at most keep models stay
// resident (public entry; evictModelsLocked is the shared core that
// runs inside LoadModelDir as well, so every load path is capped).
func Evict(keep int, recent string) {
	modelMu.Lock()
	defer modelMu.Unlock()
	evictModelsLocked(keep, recent)
}

// dumpRawFull writes the unhygiened stream with a reason header — the
// forensic view when hygiene eats an entire generation.
func dumpRawFull(modelDir, text, note string) {
	dir := filepath.Join(paths.SessionsDir(), "raw")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return
	}
	name := fmt.Sprintf("%s_%s_FULL.txt", time.Now().Format("20060102_150405"),
		strings.ReplaceAll(filepath.Base(modelDir), "/", "_"))
	f, err := os.Create(filepath.Join(dir, name))
	if err != nil {
		return
	}
	defer f.Close()
	fmt.Fprintf(f, "model: %s\nnote: %s\ngen_tokens: %d\n---\n%s\n",
		modelDir, note, LastMetrics.GenTokens, text)
}

// dumpRaw appends one generation's raw (hygiene-passed) text to a
// timestamped file under <stateRoot>/sessions/raw/. Best effort: debugging
// output must never break the chat.
func dumpRaw(modelDir, text string) {
	dir := filepath.Join(paths.SessionsDir(), "raw")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return
	}
	name := fmt.Sprintf("%s_%s.txt", time.Now().Format("20060102_150405"),
		strings.ReplaceAll(filepath.Base(modelDir), "/", "_"))
	f, err := os.Create(filepath.Join(dir, name))
	if err != nil {
		return
	}
	defer f.Close()
	fmt.Fprintf(f, "model: %s\nguard: %q\nprompt_tokens: %d\ngen_tokens: %d\n---\n%s\n",
		modelDir, LastMetrics.GuardReason, LastMetrics.PromptTokens, LastMetrics.GenTokens, text)
}

// generateChat runs one streaming completion on a loaded model through the
// shared generation core.
func generateChat(ctx context.Context, m *llm.Model, messages []llm.ChatMessage, onDelta func(string)) (string, error) {
	text, _, err := RunGeneration(ctx, m, "", messages, onDelta)
	return text, err
}

// StreamChatModel is StreamChat against an explicit model directory — the
// web UI lets each connection pick a model from the shared models root.
func StreamChatModel(ctx context.Context, modelDir string, messages []llm.ChatMessage, onDelta func(string)) (string, error) {
	m, err := LoadModelDir(modelDir)
	if err != nil {
		return "", err
	}

	genMu.Lock() // one GPU: serialize Generate across connections
	defer genMu.Unlock()

	return generateChat(ctx, m, messages, onDelta)
}

// GemmaStripThinking removes thought-channel spans the model may emit
// (<|channel>thought …<channel|>), mirroring the template's strip_thinking
// macro. Ported from gmitllm sintermodel.go (origin sprout
// pkg/localmodel/gemma_tools.go).
func GemmaStripThinking(text string) string {
	if !strings.Contains(text, "<|channel>") {
		return text
	}
	var sb strings.Builder
	rest := text
	for {
		i := strings.Index(rest, "<|channel>thought")
		if i < 0 {
			sb.WriteString(rest)
			return sb.String()
		}
		sb.WriteString(rest[:i])
		rest = rest[i:]
		end := strings.Index(rest, "<channel|>")
		if end < 0 {
			return sb.String() // unterminated thought: drop the rest
		}
		rest = rest[end+len("<channel|>"):]
	}
}

func StripThinkingTag(s string) string {
	return regexp.MustCompile(`(?s)<thinking>.*?</thinking>`).ReplaceAllString(s, "")
}

// StripWrapperTag unwraps whole-response wrappers some models emit around
// their answer (e.g. <answer>…</answer>) and strips leading code-fence
// language markers ("plaintext", "text") some models prepend.
func StripWrapperTag(s string) string {
	s = strings.TrimSpace(s)
	if m := regexp.MustCompile(`^<(commit|answer|message|title)>`).FindString(s); m != "" {
		end := regexp.MustCompile(`</(commit|answer|message|title)>`).FindStringIndex(s)
		if end != nil {
			s = s[len(m):end[0]]
		} else {
			s = s[len(m):]
		}
		s = strings.TrimSpace(s)
	}
	s = regexp.MustCompile(`^(plaintext|text|markdown)\n?`).ReplaceAllString(s, "")
	return s
}

// StripOutputNoise removes one pair of quotes or backticks the model
// sometimes wraps a whole response in. Only a matching pair with no other
// occurrence of that character inside counts, so fenced code blocks and
// answers that merely start or end with a quote keep their punctuation.
func StripOutputNoise(s string) string {
	s = strings.TrimSpace(s)
	if len(s) >= 2 {
		q := s[0]
		inner := s[1 : len(s)-1]
		if (q == '"' || q == '\'' || q == '`') && s[len(s)-1] == q && !strings.ContainsRune(inner, rune(q)) {
			s = strings.TrimSpace(inner)
		}
	}
	return s
}

func CtxBg() context.Context { return context.Background() }

// SerializeGeneration runs fn while holding the single-GPU generation
// lock, so non-streaming callers (the web fact-check) cannot interleave
// with streaming turns.
func SerializeGeneration(fn func()) {
	genMu.Lock()
	defer genMu.Unlock()
	fn()
}

// EndOfMessage is the sentinel line appended after one-shot output so
// stream consumers (chat/server.py) know the response is complete even
// when the final line looks like ordinary text.
const EndOfMessage = "[END_OF_MESSAGE]"

// Generation parameters for chat. Higher temperature than gmitllm's 0.2 —
// conversation benefits from a little more variety. The maxTokens cap
// lives in the config package (tunable via SPROUT_LOCAL_MAX_TOKENS or
// -max-tokens).
const temperature = 0.3

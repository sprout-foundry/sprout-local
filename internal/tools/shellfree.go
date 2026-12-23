package tools

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
)

// shellFreeStage is one command of a shell-free pipeline.
type shellFreeStage struct {
	args        []string
	quietStderr bool // 2>/dev/null
}

// shellInterpreters may not be the first word of a yolo command: running
// one would bring back the shell that yolo mode leaves out.
var shellInterpreters = map[string]bool{
	"sh": true, "bash": true, "dash": true, "zsh": true, "ksh": true, "fish": true, "busybox": true,
}

// parseShellFree splits a command line the way a POSIX shell would for
// quoting, but without expansion: single quotes are literal, double quotes
// and backslashes escape, unquoted | separates pipeline stages, and
// unquoted glob words match files under dir. Everything that would need a
// real shell (chaining, file redirects, $ and backticks) is refused with a
// message that says what to do instead.
func parseShellFree(line, dir string) ([]shellFreeStage, error) {
	var (
		stages []shellFreeStage
		cur    shellFreeStage
		word   strings.Builder
		inWord bool
		glob   bool // the word has an unquoted * ? or [
	)
	endWord := func() error {
		if !inWord {
			return nil
		}
		w := word.String()
		word.Reset()
		inWord = false
		switch w {
		case "2>/dev/null":
			cur.quietStderr = true
			return nil
		case "2>&1":
			return nil // stderr is already captured with stdout
		case "2>":
			return fmt.Errorf("write the redirect as one word: 2>/dev/null")
		}
		if glob {
			glob = false
			if matches := globUnder(dir, w); len(matches) > 0 {
				cur.args = append(cur.args, matches...)
				return nil
			}
		}
		cur.args = append(cur.args, w)
		return nil
	}
	endStage := func() error {
		if err := endWord(); err != nil {
			return err
		}
		if len(cur.args) == 0 {
			return fmt.Errorf("empty command in pipeline")
		}
		if shellInterpreters[filepath.Base(cur.args[0])] {
			return fmt.Errorf("refusing %s: run the command directly (pipes, quotes and globs work without a shell)", cur.args[0])
		}
		stages = append(stages, cur)
		cur = shellFreeStage{}
		return nil
	}

	rs := []rune(line)
	for i := 0; i < len(rs); i++ {
		r := rs[i]
		switch {
		case r == '\'':
			inWord = true
			j := i + 1
			for j < len(rs) && rs[j] != '\'' {
				j++
			}
			if j == len(rs) {
				return nil, fmt.Errorf("unterminated single quote")
			}
			word.WriteString(string(rs[i+1 : j]))
			i = j
		case r == '"':
			inWord = true
			j := i + 1
			for ; j < len(rs) && rs[j] != '"'; j++ {
				switch rs[j] {
				case '$', '`':
					return nil, fmt.Errorf("refusing %s: no variable or command expansion here — use single quotes for a literal", string(rs[j]))
				case '\\':
					if j+1 < len(rs) && strings.ContainsRune(`"\`, rs[j+1]) {
						j++
					}
				}
				word.WriteRune(rs[j])
			}
			if j == len(rs) {
				return nil, fmt.Errorf("unterminated double quote")
			}
			i = j
		case r == '\\':
			if i+1 == len(rs) {
				return nil, fmt.Errorf("trailing backslash")
			}
			inWord = true
			i++
			word.WriteRune(rs[i])
		case r == ' ' || r == '\t':
			if err := endWord(); err != nil {
				return nil, err
			}
		case r == '\n' || r == '\r':
			return nil, fmt.Errorf("refusing a newline: run one command or pipeline per call")
		case r == '|':
			if i+1 < len(rs) && rs[i+1] == '|' {
				return nil, fmt.Errorf("refusing ||: run each command in its own call")
			}
			if err := endStage(); err != nil {
				return nil, err
			}
		case r == ';' || r == '&':
			if r == '&' && inWord && word.String() == "2>" {
				word.WriteRune(r)
				continue
			}
			return nil, fmt.Errorf("refusing %s: run each command in its own call", chainName(rs, i))
		case r == '>' || r == '<':
			if r == '>' && inWord && word.String() == "2" {
				word.WriteRune(r)
				continue
			}
			return nil, fmt.Errorf("refusing redirect %s: output comes back to you directly; use write_file to save it", string(r))
		case r == '$' || r == '`':
			return nil, fmt.Errorf("refusing %s: no variable or command expansion here — use single quotes for a literal", string(r))
		default:
			if strings.ContainsRune("*?[", r) {
				glob = true
			}
			inWord = true
			word.WriteRune(r)
		}
	}
	if err := endStage(); err != nil {
		return nil, err
	}
	return stages, nil
}

func chainName(rs []rune, i int) string {
	if rs[i] == '&' && i+1 < len(rs) && rs[i+1] == '&' {
		return "&&"
	}
	return string(rs[i])
}

// globUnder expands pattern against the filesystem, relative patterns
// relative to dir, returning matches in the pattern's own form.
func globUnder(dir, pattern string) []string {
	if filepath.IsAbs(pattern) {
		m, _ := filepath.Glob(pattern)
		return m
	}
	m, _ := filepath.Glob(filepath.Join(dir, pattern))
	for i, p := range m {
		if rel, err := filepath.Rel(dir, p); err == nil {
			m[i] = rel
		}
	}
	return m
}

// lockedBuffer is a bytes.Buffer safe for the concurrent stderr writes of
// a pipeline's stages.
type lockedBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *lockedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

// runShellFree runs a parsed pipeline in dir, each stage's stdout feeding
// the next stage's stdin. It returns the combined stdout and stderr, and
// the last stage's error, as a shell without pipefail would.
func runShellFree(ctx context.Context, stages []shellFreeStage, dir string) ([]byte, error) {
	var out lockedBuffer
	cmds := make([]*exec.Cmd, len(stages))
	// The parent's copies of the pipe ends; closed once every stage has
	// started, so each reader sees EOF when its writer exits.
	var ends []*os.File
	closeEnds := func() {
		for _, f := range ends {
			_ = f.Close()
		}
		ends = nil
	}
	defer closeEnds()
	for i, st := range stages {
		c := exec.CommandContext(ctx, st.args[0], st.args[1:]...)
		c.Dir = dir
		if st.quietStderr {
			c.Stderr = io.Discard
		} else {
			c.Stderr = &out
		}
		if i > 0 {
			r, w, err := os.Pipe()
			if err != nil {
				return nil, err
			}
			ends = append(ends, r, w)
			cmds[i-1].Stdout = w
			c.Stdin = r
		}
		cmds[i] = c
	}
	cmds[len(cmds)-1].Stdout = &out
	for i, c := range cmds {
		if err := c.Start(); err != nil {
			closeEnds()
			for _, started := range cmds[:i] {
				_ = started.Process.Kill()
				_ = started.Wait()
			}
			return out.buf.Bytes(), err
		}
	}
	closeEnds()
	var last error
	for _, c := range cmds {
		last = c.Wait()
	}
	return out.buf.Bytes(), last
}

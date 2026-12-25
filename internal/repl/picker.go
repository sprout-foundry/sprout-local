package repl

// ---------------------------------------------------------------------------
// picker.go — interactive model selection for the REPL.
//
// /model with no argument opens a list picker: arrow keys (or j/k) move,
// Enter selects, Ctrl-C / q / Esc cancels, and typing filters the list
// (type-ahead). The list is architecture-aware — chatmodel.AvailableModels
// already returns GGUF files when a llama.cpp server owns inference and MLX
// model directories otherwise — so a Snapdragon box never sees mlx dirs.
//
// When stdin/stdout are not a TTY (piped, scripted) the picker degrades to
// a numbered list and reads a line, so it never hangs a non-interactive
// session.
// ---------------------------------------------------------------------------

import (
	"bufio"
	"fmt"
	"os"
	"strings"

	"golang.org/x/term"

	"github.com/sprout-foundry/sprout-local/internal/chatmodel"
	"github.com/sprout-foundry/sprout-local/internal/mdterm"
)

// pickModel runs the interactive picker over names (the architecture-
// filtered model list) and returns the selected name, or "" when the user
// cancels. current is the name to pre-select (the session model).
func pickModel(reader *bufio.Reader, names []string, current string) string {
	if len(names) == 0 {
		return ""
	}
	fd := int(os.Stdin.Fd())
	if !term.IsTerminal(fd) || !term.IsTerminal(int(os.Stdout.Fd())) {
		return pickModelLinear(names, current)
	}
	return pickModelInteractive(reader, names, current)
}

// pickModelLinear is the non-TTY fallback: print a numbered list, read a
// number (or a name), return the match.
func pickModelLinear(names []string, current string) string {
	fmt.Println("Installed models:")
	for i, n := range names {
		mark := "  "
		if n == current {
			mark = "* "
		}
		fmt.Printf("%s%2d. %s\n", mark, i+1, n)
	}
	fmt.Print("Select model [number or name, blank to cancel]: ")
	line, _ := bufio.NewReader(os.Stdin).ReadString('\n')
	sel := strings.TrimSpace(line)
	if sel == "" {
		return ""
	}
	// Numeric selection.
	if idx := parseIntSafe(sel); idx >= 1 && idx <= len(names) {
		return names[idx-1]
	}
	// Name selection (exact or unique prefix).
	for _, n := range names {
		if n == sel {
			return n
		}
	}
	var matches []string
	for _, n := range names {
		if strings.HasPrefix(n, sel) {
			matches = append(matches, n)
		}
	}
	if len(matches) == 1 {
		return matches[0]
	}
	fmt.Printf("%s ambiguous or unknown %q\n", mdterm.AnsiStyle("Error:", mdterm.AnsiRed), sel)
	return ""
}

func parseIntSafe(s string) int {
	n := 0
	if s == "" {
		return 0
	}
	for _, r := range s {
		if r < '0' || r > '9' {
			return 0
		}
		n = n*10 + int(r-'0')
	}
	return n
}

// pickModelInteractive is the TTY picker: a redrawn list with a cursor,
// arrow/j/k navigation, and a filter line fed by any printable input.
func pickModelInteractive(reader *bufio.Reader, names []string, current string) string {
	state, err := term.MakeRaw(int(os.Stdin.Fd()))
	if err != nil {
		// Can't get raw mode (not a real terminal): fall back.
		return pickModelLinear(names, current)
	}
	defer term.Restore(int(os.Stdin.Fd()), state)

	cursor := 0
	for i, n := range names {
		if n == current {
			cursor = i
			break
		}
	}
	filter := ""
	matches := names

	draw := func() {
		// Move to start, clear the region we own, redraw.
		var b strings.Builder
		b.WriteString("\x1b[H\x1b[2J") // home + clear (simple, flicker-free enough)
		b.WriteString(mdterm.AnsiStyle("Select a model", mdterm.AnsiBold) +
			mdterm.AnsiStyle("  (↑/↓ move, type to filter, Enter select, q/Esc cancel)", mdterm.AnsiGray) + "\n\n")
		if filter != "" {
			b.WriteString(mdterm.AnsiStyle("filter: ", mdterm.AnsiGray) + filter + "\n\n")
		}
		if len(matches) == 0 {
			b.WriteString(mdterm.AnsiStyle("  no models match", mdterm.AnsiGray) + "\n")
		}
		for i, n := range matches {
			line := "  " + n
			if n == current {
				line += mdterm.AnsiStyle("  (current)", mdterm.AnsiGray)
			}
			if i == cursor {
				b.WriteString(mdterm.AnsiStyle("❯ "+line, mdterm.AnsiCyan) + "\n")
			} else {
				b.WriteString(line + "\n")
			}
		}
		fmt.Print(b.String())
	}

	applyFilter := func() {
		matches = nil
		lower := strings.ToLower(filter)
		for _, n := range names {
			if lower == "" || strings.Contains(strings.ToLower(n), lower) {
				matches = append(matches, n)
			}
		}
		if cursor >= len(matches) {
			cursor = len(matches) - 1
		}
		if cursor < 0 {
			cursor = 0
		}
	}

	draw()
	var keyBuf []byte
	for {
		// Read one byte at a time so arrow keys (ESC sequences) decode.
		b, err := reader.ReadByte()
		if err != nil {
			return ""
		}
		keyBuf = append(keyBuf, b)

		switch {
		case keyBuf[0] == 3: // Ctrl-C cancels.
			fmt.Print("\x1b[H\x1b[2J")
			return ""
		case keyBuf[0] == 27: // ESC: start of a sequence, or a bare cancel.
			if len(keyBuf) == 1 {
				fmt.Print("\x1b[H\x1b[2J")
				return ""
			}
			if len(keyBuf) >= 3 {
				switch keyBuf[len(keyBuf)-1] {
				case 'A': // up
					if cursor > 0 {
						cursor--
					}
				case 'B': // down
					if cursor < len(matches)-1 {
						cursor++
					}
				}
			}
			keyBuf = nil
			draw()
		case keyBuf[0] == '\r' || keyBuf[0] == '\n':
			// Enter: select.
			if cursor >= 0 && cursor < len(matches) {
				fmt.Print("\x1b[H\x1b[2J")
				return matches[cursor]
			}
			keyBuf = nil
		case keyBuf[0] == 127 || keyBuf[0] == 8: // Backspace
			if len(filter) > 0 {
				filter = filter[:len(filter)-1]
				applyFilter()
			}
			keyBuf = nil
			draw()
		case keyBuf[0] == 'q' && len(keyBuf) == 1 && filter == "":
			// 'q' cancels — but only when the filter is empty, so typing
			// a filter that contains q still works.
			fmt.Print("\x1b[H\x1b[2J")
			return ""
		case (keyBuf[0] == 'k' || keyBuf[0] == 'j') && len(keyBuf) == 1 && filter == "":
			// k/j vim navigation, only when not typing a filter (arrow
			// keys are the primary path).
			if keyBuf[0] == 'k' && cursor > 0 {
				cursor--
			}
			if keyBuf[0] == 'j' && cursor < len(matches)-1 {
				cursor++
			}
			keyBuf = nil
			draw()
		case keyBuf[0] >= 32 && keyBuf[0] < 127:
			// Printable: append to the filter.
			filter += string(keyBuf[0])
			applyFilter()
			keyBuf = nil
			draw()
		default:
			keyBuf = nil
		}
	}
}

// modelNamesForPicker returns the architecture-filtered model list for the
// picker, plus the current session model name to pre-select.
func modelNamesForPicker(active string) (names []string, current string) {
	names = chatmodel.AvailableModels()
	if active != "" {
		current = baseName(active)
	} else {
		current = ""
	}
	return names, current
}

func baseName(p string) string {
	if i := strings.LastIndexAny(p, "/\\"); i >= 0 {
		return p[i+1:]
	}
	return p
}

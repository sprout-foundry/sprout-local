package tools

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestParseShellFree(t *testing.T) {
	dir := t.TempDir()
	for _, f := range []string{"a.txt", "b.txt", "c.go"} {
		if err := os.WriteFile(filepath.Join(dir, f), nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, tc := range []struct {
		line  string
		want  [][]string
		quiet []bool
	}{
		{`find internal -name '*.go' | wc -l`, [][]string{{"find", "internal", "-name", "*.go"}, {"wc", "-l"}}, nil},
		{`grep "a b" file`, [][]string{{"grep", "a b", "file"}}, nil},
		{`grep 'x$' 'a;b' "q\"uote"`, [][]string{{"grep", "x$", "a;b", `q"uote`}}, nil},
		{`find . -exec echo {} \;`, [][]string{{"find", ".", "-exec", "echo", "{}", ";"}}, nil},
		{`ls *.txt`, [][]string{{"ls", "a.txt", "b.txt"}}, nil},
		{`ls *.none`, [][]string{{"ls", "*.none"}}, nil},
		{`ls '*.txt'`, [][]string{{"ls", "*.txt"}}, nil},
		{`find . 2>/dev/null | head -3`, [][]string{{"find", "."}, {"head", "-3"}}, []bool{true, false}},
		{`ls 2>&1`, [][]string{{"ls"}}, nil},
	} {
		stages, err := parseShellFree(tc.line, dir)
		if err != nil {
			t.Errorf("%s: %v", tc.line, err)
			continue
		}
		var got [][]string
		for i, s := range stages {
			got = append(got, s.args)
			if tc.quiet != nil && s.quietStderr != tc.quiet[i] {
				t.Errorf("%s: stage %d quietStderr = %v", tc.line, i, s.quietStderr)
			}
		}
		if !reflect.DeepEqual(got, tc.want) {
			t.Errorf("%s:\n got %q\nwant %q", tc.line, got, tc.want)
		}
	}
}

func TestParseShellFreeRefusals(t *testing.T) {
	for line, want := range map[string]string{
		"ls; rm x":            "refusing ;",
		"ls && rm x":          "refusing &&",
		"ls || rm x":          "refusing ||",
		"sleep 1 &":           "refusing &",
		"ls > out":            "refusing redirect >",
		"wc < in":             "refusing redirect <",
		"echo $HOME":          "refusing $",
		"echo `id`":           "refusing `",
		`echo "$HOME"`:        "refusing $",
		"sh -c ls":            "refusing sh",
		"/bin/bash -c ls":     "refusing /bin/bash",
		"ls | bash":           "refusing bash",
		"ls\nrm x":            "newline",
		"echo 'open":          "unterminated single quote",
		`echo "open`:          "unterminated double quote",
		"ls | | wc":           "empty command",
		"find . 2> /dev/null": "2>/dev/null",
		"ls \\":               "trailing backslash",
	} {
		_, err := parseShellFree(line, t.TempDir())
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%q: err = %v, want it to mention %q", line, err, want)
		}
	}
}

func runLine(t *testing.T, line, dir string) (string, error) {
	t.Helper()
	stages, err := parseShellFree(line, dir)
	if err != nil {
		t.Fatalf("%s: %v", line, err)
	}
	out, err := runShellFree(context.Background(), stages, dir)
	return strings.TrimSpace(string(out)), err
}

func TestRunShellFree(t *testing.T) {
	dir := t.TempDir()
	if out, err := runLine(t, `printf 'a\nb\nc\n' | wc -l`, dir); err != nil || out != "3" {
		t.Errorf("pipeline = %q, %v; want 3", out, err)
	}
	if out, err := runLine(t, `seq 1 100000 | sort -n | tail -1`, dir); err != nil || out != "100000" {
		t.Errorf("long pipeline = %q, %v; want 100000", out, err)
	}
	if out, _ := runLine(t, `ls no-such-file 2>/dev/null`, dir); out != "" {
		t.Errorf("2>/dev/null kept stderr: %q", out)
	}
	if out, _ := runLine(t, `ls no-such-file`, dir); !strings.Contains(out, "no-such-file") {
		t.Errorf("stderr not captured: %q", out)
	}
	if out, err := runLine(t, `ls no-such-file | wc -l`, dir); err != nil || !strings.HasSuffix(out, "0") {
		t.Errorf("last stage decides the status: %q, %v", out, err)
	}
	if _, err := runLine(t, `no-such-program-xyz`, dir); err == nil {
		t.Error("missing program did not error")
	}
}

package config

import "testing"

func TestParseOnOff(t *testing.T) {
	for in, want := range map[string]bool{"on": true, " ON ": true, "1": true, "yes": true, "off": false, "0": false, "No": false} {
		if got, ok := ParseOnOff(in); !ok || got != want {
			t.Errorf("ParseOnOff(%q) = %v, %v; want %v, true", in, got, ok, want)
		}
	}
	if _, ok := ParseOnOff("maybe"); ok {
		t.Error("ParseOnOff(maybe) accepted")
	}
}

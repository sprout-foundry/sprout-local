//go:build darwin && arm64 && cgo

package chatmodel

// Register every sinter model architecture on Apple Silicon (MLX backend).
import (
	_ "github.com/sprout-foundry/sinter/llm/all"
)

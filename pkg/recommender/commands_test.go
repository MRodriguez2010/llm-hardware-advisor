package recommender

import (
	"github.com/MRodriguez2010/llm-hardware-advisor/pkg/models"
	"strings"
	"testing"
)

func TestInstallSuggestionsRejectShellMetadata(t *testing.T) {
	for _, name := range []string{"model;touch /tmp/pwned", "$(id)", "model\nwhoami", "--help"} {
		model := &models.Model{Name: name, HuggingFaceURL: "https://huggingface.co/example/model"}
		command := installCommandFor(model, &models.Quant{}, string(models.RuntimeOllama), "linux")
		if !strings.HasPrefix(command, "# Review") {
			t.Fatalf("unsafe suggestion: %s", command)
		}
	}
	command := ollamaBootstrapCommand("qwen3:4b", "linux")
	if strings.Contains(command, "| sh") || !strings.Contains(command, "ollama pull qwen3:4b") {
		t.Fatalf("unexpected suggestion: %s", command)
	}
}

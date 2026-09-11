package recommender

import (
	"testing"

	"github.com/MRodriguez2010/llm-hardware-advisor/pkg/hardware"
	"github.com/MRodriguez2010/llm-hardware-advisor/pkg/models"
)

func curatedDB(t *testing.T) *models.Database {
	t.Helper()
	db := models.NewDatabaseWithCacheDir(t.TempDir())
	db.Load()
	if len(db.Models) == 0 {
		t.Fatal("expected curated models to load")
	}
	return db
}

func TestHybridFixturePrefersResponsiveModel(t *testing.T) {
	// 8 GB VRAM + 128 GB RAM. Large dense models (qwen3:32b, gemma3:27b,
	// deepseek-r1:32b) fit technically but only ~25% lives in VRAM, so
	// throughput is painfully slow. The top pick should be something the user
	// will actually enjoy using: a fully GPU-resident smaller model, or a MoE
	// whose active parameters keep it fast even in hybrid.
	hw := &hardware.Info{
		OS:     "linux",
		Arch:   "amd64",
		CPU:    hardware.CPUInfo{Model: "Ryzen 7 5800X", Cores: 8, Threads: 16},
		Memory: hardware.MemoryInfo{TotalBytes: 128 * 1024 * 1024 * 1024},
		GPUs:   []hardware.GPUDevice{{Name: "RTX 2080 SUPER", VRAMBytes: 8 * 1024 * 1024 * 1024, Vendor: "nvidia"}},
	}
	engine := New(hw, curatedDB(t), GoalBalanced)
	results := engine.Recommend()
	if len(results) == 0 || len(results[0].Items) == 0 {
		t.Fatal("expected recommendations")
	}
	top := results[0].Items[0]
	// Hard floor: top pick must be at least "usable" interactively.
	if top.SpeedTokPerSec < 10 {
		t.Fatalf("top pick %s is too slow for interactive use (%.1f tok/s)", top.DisplayName(), top.SpeedTokPerSec)
	}
	// No dense 32B/27B model should be crowned best on this hardware.
	switch top.DisplayName() {
	case "qwen3:32b", "gemma3:27b", "deepseek-r1:32b", "qwen2.5-coder:32b":
		t.Fatalf("dense %s should not win on 8GB VRAM + 128GB RAM (would be painfully slow in hybrid)", top.DisplayName())
	}
}

func TestLowVRAMHybridKeepsSlowModelOutOfTop(t *testing.T) {
	// Smoke test: every category that surfaces picks must have a top item whose
	// responsiveness is at least "slow" (>= 6 tok/s) on this hardware, not
	// "painful" or "unusable".
	hw := &hardware.Info{
		OS:     "linux",
		Arch:   "amd64",
		CPU:    hardware.CPUInfo{Model: "Ryzen 7 5800X", Cores: 8, Threads: 16},
		Memory: hardware.MemoryInfo{TotalBytes: 128 * 1024 * 1024 * 1024},
		GPUs:   []hardware.GPUDevice{{Name: "RTX 2080 SUPER", VRAMBytes: 8 * 1024 * 1024 * 1024, Vendor: "nvidia"}},
	}
	engine := New(hw, curatedDB(t), GoalBalanced)
	results := engine.Recommend()
	for _, cat := range results {
		if cat.Category == models.CatEmbeddings {
			continue
		}
		if len(cat.Items) == 0 {
			continue
		}
		top := cat.Items[0]
		if top.SpeedTokPerSec < 6 {
			t.Fatalf("category %s top pick %s is %.1f tok/s (below usable floor)", cat.Category, top.DisplayName(), top.SpeedTokPerSec)
		}
	}
}

func TestCPUHighRAMFixturePrefersCPUDeployableModel(t *testing.T) {
	hw := &hardware.Info{
		OS:     "linux",
		Arch:   "amd64",
		CPU:    hardware.CPUInfo{Model: "EPYC", Cores: 32, Threads: 64},
		Memory: hardware.MemoryInfo{TotalBytes: 96 * 1024 * 1024 * 1024},
	}
	engine := New(hw, curatedDB(t), GoalBalanced)
	results := engine.Recommend()
	if len(results) == 0 || len(results[0].Items) == 0 {
		t.Fatal("expected recommendations")
	}
	if results[0].Items[0].Profile != "CPU_HIGH_RAM" {
		t.Fatalf("expected CPU_HIGH_RAM profile, got %s", results[0].Items[0].Profile)
	}
}

func TestCodingGoalPrefersCodingModel(t *testing.T) {
	hw := &hardware.Info{
		OS:     "linux",
		Arch:   "amd64",
		CPU:    hardware.CPUInfo{Model: "Ryzen 9", Cores: 12, Threads: 24},
		Memory: hardware.MemoryInfo{TotalBytes: 128 * 1024 * 1024 * 1024},
		GPUs:   []hardware.GPUDevice{{Name: "RTX 4090", VRAMBytes: 24 * 1024 * 1024 * 1024, Vendor: "nvidia"}},
	}
	engine := New(hw, curatedDB(t), GoalCoding)
	results := engine.Recommend()
	var coding CategoryResult
	for _, res := range results {
		if res.Category == models.CatCoding {
			coding = res
		}
	}
	if len(coding.Items) == 0 {
		t.Fatal("expected coding recommendations")
	}
	if coding.Items[0].WhyChosen != "Best Coding" {
		t.Fatalf("expected coding winner, got %s", coding.Items[0].WhyChosen)
	}
}

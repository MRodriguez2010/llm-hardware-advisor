package models

import (
	"sort"
	"time"
)

type Category string

type Runtime string

const (
	CatBestOverall Category = "best_overall"
	CatReasoning   Category = "reasoning"
	CatCoding      Category = "coding"
	CatFast        Category = "fast"
	CatEmbeddings  Category = "embeddings"
	CatVision      Category = "vision"
)

const (
	RuntimeOllama   Runtime = "Ollama"
	RuntimeLlamaCPP Runtime = "llama.cpp"
	RuntimeVLLM     Runtime = "vLLM"
	RuntimeExLlama  Runtime = "exllamav2"
)

var CategoryLabels = map[Category]string{
	CatBestOverall: "Best Overall",
	CatReasoning:   "Reasoning / Agents / Long Sessions",
	CatCoding:      "Coding",
	CatFast:        "Fast / 24-7 Background Agents",
	CatEmbeddings:  "Embeddings",
	CatVision:      "Vision",
}

var CategoryOrder = []Category{CatBestOverall, CatReasoning, CatCoding, CatFast, CatEmbeddings, CatVision}

type Quant struct {
	Label   string  `json:"label"`
	Bits    int     `json:"bits"`
	SizeGB  float64 `json:"size_gb"`
	Quality float64 `json:"quality"`
}

type ArtifactSupport struct {
	GGUF             bool `json:"gguf"`
	AWQ              bool `json:"awq"`
	GPTQ             bool `json:"gptq"`
	EXL2             bool `json:"exl2"`
	Ollama           bool `json:"ollama"`
	VLLM             bool `json:"vllm"`
	LlamaCPP         bool `json:"llama_cpp"`
	OfficialRepo     bool `json:"official_repo"`
	OfficialQuant    bool `json:"official_quant"`
	TrustedPublisher bool `json:"trusted_publisher"`
	RepoTreeChecked  bool `json:"repo_tree_checked"`
	Inferred         bool `json:"inferred"`
}

type CapabilityProfile struct {
	Benchmarks    map[Category]float64 `json:"benchmarks,omitempty"`
	ToolUse       float64              `json:"tool_use"`
	Multilingual  float64              `json:"multilingual"`
	Coding        float64              `json:"coding"`
	Reasoning     float64              `json:"reasoning"`
	Embedding     float64              `json:"embedding"`
	Vision        float64              `json:"vision"`
	LongContext   float64              `json:"long_context"`
	Freshness     float64              `json:"freshness"`
	Evidence      float64              `json:"evidence"`
	ReleaseFamily string               `json:"release_family,omitempty"`
}

type Model struct {
	ID         string  `json:"id"`
	Name       string  `json:"name"`
	Family     string  `json:"family"`
	Parameters float64 `json:"parameters_b"`
	// ActiveParameters is the effective active-expert parameter count for MoE
	// models (e.g. Qwen3-30B-A3B ~ 3B, Mixtral 8x7B ~ 13B). For dense models it
	// equals Parameters. Used for realistic speed and hybrid fitness estimates.
	ActiveParameters float64           `json:"active_parameters_b,omitempty"`
	ContextWindow    int               `json:"context_window"`
	Categories       []Category        `json:"categories"`
	Quants           []Quant           `json:"quants"`
	License          string            `json:"license"`
	Source           string            `json:"source"`
	Curated          bool              `json:"curated,omitempty"`
	Author           string            `json:"author,omitempty"`
	Downloads        int               `json:"downloads,omitempty"`
	LibraryName      string            `json:"library_name,omitempty"`
	LastModified     time.Time         `json:"last_modified,omitempty"`
	Description      string            `json:"description"`
	HuggingFaceURL   string            `json:"huggingface_url,omitempty"`
	Artifacts        ArtifactSupport   `json:"artifacts,omitempty"`
	Capability       CapabilityProfile `json:"capability,omitempty"`
}

// EffectiveActiveParams returns the parameter count that actually runs per
// forward pass. For dense models this is Parameters; for MoE models this is
// the explicitly configured ActiveParameters, falling back to a conservative
// name-based inference when active params are unknown.
func (m *Model) EffectiveActiveParams() float64 {
	if m.ActiveParameters > 0 {
		return m.ActiveParameters
	}
	return m.Parameters
}

func (m *Model) DownloadURL() string {
	if m.HuggingFaceURL != "" {
		return m.HuggingFaceURL
	}
	if m.Source == "huggingface" {
		return "https://huggingface.co/" + m.Name
	}
	return ""
}

func (m *Model) HasCategory(c Category) bool {
	for _, cat := range m.Categories {
		if cat == c {
			return true
		}
	}
	return false
}

func (m *Model) BenchmarkFor(c Category) float64 {
	if m.Capability.Benchmarks != nil {
		if v, ok := m.Capability.Benchmarks[c]; ok {
			return v
		}
	}
	return 0.55
}

func (m *Model) BestQuantForVRAM(vramGB float64) *Quant {
	var best *Quant
	for i := range m.Quants {
		q := &m.Quants[i]
		needed := q.SizeGB * 1.20
		if needed <= vramGB {
			if best == nil || q.Quality > best.Quality {
				best = q
			}
		}
	}
	return best
}

func (m *Model) BestQuantForRAM(ramGB float64) *Quant {
	var best *Quant
	for i := range m.Quants {
		q := &m.Quants[i]
		needed := q.SizeGB * 1.30
		if needed <= ramGB {
			if best == nil || q.Quality > best.Quality {
				best = q
			}
		}
	}
	return best
}

func (m *Model) SupportedRuntimes() []string {
	var out []string
	if m.Artifacts.Ollama {
		out = append(out, string(RuntimeOllama))
	}
	if m.Artifacts.LlamaCPP {
		out = append(out, string(RuntimeLlamaCPP))
	}
	if m.Artifacts.VLLM {
		out = append(out, string(RuntimeVLLM))
	}
	if m.Artifacts.EXL2 || m.Artifacts.GPTQ || m.Artifacts.AWQ {
		out = append(out, string(RuntimeExLlama))
	}
	sort.Strings(out)
	return out
}

func (m *Model) SmallestQuant() *Quant {
	if len(m.Quants) == 0 {
		return nil
	}
	smallest := &m.Quants[0]
	for i := range m.Quants {
		if m.Quants[i].SizeGB < smallest.SizeGB {
			smallest = &m.Quants[i]
		}
	}
	return smallest
}

func EstimateQuants(paramsB float64) []Quant {
	return []Quant{
		{Label: "Q4_K_M", Bits: 4, SizeGB: paramsB * 0.55, Quality: 0.70},
		{Label: "Q5_K_M", Bits: 5, SizeGB: paramsB * 0.68, Quality: 0.80},
		{Label: "Q6_K", Bits: 6, SizeGB: paramsB * 0.80, Quality: 0.88},
		{Label: "Q8_0", Bits: 8, SizeGB: paramsB * 1.07, Quality: 0.95},
		{Label: "FP16", Bits: 16, SizeGB: paramsB * 2.0, Quality: 1.00},
	}
}

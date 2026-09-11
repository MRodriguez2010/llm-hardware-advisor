package models

import "strings"

func BuildCuratedModel(idPrefix, name string, params float64, ctx int, categories []Category, license, desc, hfURL string) Model {
	m := Model{
		ID:             idPrefix + name,
		Name:           name,
		Family:         strings.Split(name, ":")[0],
		Parameters:     params,
		ContextWindow:  ctx,
		Categories:     categories,
		Quants:         EstimateQuants(params),
		License:        license,
		Source:         strings.TrimSuffix(idPrefix, ":"),
		Curated:        true,
		Description:    desc,
		HuggingFaceURL: hfURL,
	}
	applyCuratedMetadata(&m)
	return m
}

func applyCuratedMetadata(m *Model) {
	name := strings.ToLower(m.Name)
	m.Capability = CapabilityProfile{
		Benchmarks:   map[Category]float64{},
		ToolUse:      0.70,
		Multilingual: 0.65,
		Coding:       0.45,
		Reasoning:    0.55,
		Embedding:    0.20,
		Vision:       0.10,
		LongContext:  normalizeContext(m.ContextWindow),
		Freshness:    0.72,
		Evidence:     0.80,
	}
	m.Artifacts = ArtifactSupport{
		GGUF:             true,
		Ollama:           m.Source == "ollama",
		LlamaCPP:         true,
		OfficialRepo:     isOfficialURL(strings.ToLower(m.DownloadURL())),
		TrustedPublisher: true,
		Inferred:         false,
	}
	if m.Artifacts.OfficialRepo {
		m.Artifacts.OfficialQuant = true
	}

	switch {
	case strings.Contains(name, "qwen3:30b"):
		setBenchmarks(m, 0.95, 0.94, 0.84, 0.80, 0.20, 0.12)
		m.Capability.ToolUse, m.Capability.Multilingual, m.Capability.Reasoning = 0.90, 0.94, 0.95
		m.Capability.Freshness = 0.98
		m.Artifacts.VLLM, m.Artifacts.AWQ = true, true
		// Qwen3-30B-A3B is a MoE with ~3B active parameters per token.
		m.ActiveParameters = 3.0
	case strings.Contains(name, "qwen3:32b"):
		setBenchmarks(m, 0.94, 0.95, 0.84, 0.78, 0.20, 0.12)
		m.Capability.ToolUse, m.Capability.Multilingual, m.Capability.Reasoning = 0.90, 0.94, 0.96
		m.Capability.Freshness = 0.98
		m.Artifacts.VLLM, m.Artifacts.AWQ = true, true
	case strings.Contains(name, "qwen3:14b"):
		setBenchmarks(m, 0.90, 0.90, 0.78, 0.86, 0.20, 0.10)
		m.Capability.ToolUse, m.Capability.Multilingual, m.Capability.Reasoning = 0.87, 0.94, 0.89
		m.Capability.Freshness = 0.98
		m.Artifacts.VLLM, m.Artifacts.AWQ = true, true
	case strings.Contains(name, "qwen3:8b"):
		setBenchmarks(m, 0.84, 0.86, 0.74, 0.89, 0.18, 0.08)
		m.Capability.ToolUse, m.Capability.Multilingual, m.Capability.Reasoning = 0.84, 0.93, 0.84
		m.Capability.Freshness = 0.98
		m.Artifacts.VLLM, m.Artifacts.AWQ = true, true
	case strings.Contains(name, "qwen3:4b"):
		setBenchmarks(m, 0.72, 0.70, 0.62, 0.96, 0.16, 0.06)
		m.Capability.ToolUse, m.Capability.Multilingual, m.Capability.Reasoning = 0.76, 0.90, 0.66
		m.Capability.Freshness = 0.98
		m.Artifacts.VLLM, m.Artifacts.AWQ = true, true
	case strings.Contains(name, "deepseek-r1:32b"):
		setBenchmarks(m, 0.84, 0.98, 0.76, 0.54, 0.16, 0.08)
		m.Capability.ToolUse, m.Capability.Reasoning, m.Capability.LongContext = 0.78, 0.99, 0.93
		m.Capability.Freshness = 0.95
		m.Artifacts.VLLM, m.Artifacts.AWQ = true, true
	case strings.Contains(name, "deepseek-r1:14b"):
		setBenchmarks(m, 0.78, 0.92, 0.72, 0.70, 0.16, 0.08)
		m.Capability.ToolUse, m.Capability.Reasoning = 0.74, 0.93
		m.Capability.Freshness = 0.95
		m.Artifacts.VLLM, m.Artifacts.AWQ = true, true
	case strings.Contains(name, "deepseek-coder-v2"):
		setBenchmarks(m, 0.78, 0.75, 0.95, 0.60, 0.10, 0.05)
		m.Capability.Coding, m.Capability.ToolUse = 0.97, 0.84
		m.Capability.Freshness = 0.95
		m.Artifacts.VLLM, m.Artifacts.AWQ = true, true
	case strings.Contains(name, "devstral"):
		setBenchmarks(m, 0.84, 0.82, 0.98, 0.58, 0.08, 0.05)
		m.Capability.Coding, m.Capability.ToolUse, m.Capability.LongContext = 0.99, 0.93, 1.0
		m.Capability.Freshness = 0.97
		m.Artifacts.VLLM, m.Artifacts.AWQ = true, true
	case strings.Contains(name, "qwen2.5-coder:32b"):
		setBenchmarks(m, 0.78, 0.72, 0.95, 0.45, 0.08, 0.05)
		m.Capability.Coding = 0.97
		m.Capability.ToolUse = 0.88
		m.Capability.Freshness = 0.92
		m.Artifacts.VLLM, m.Artifacts.AWQ = true, true
	case strings.Contains(name, "qwen2.5-coder:14b"):
		setBenchmarks(m, 0.74, 0.68, 0.90, 0.65, 0.08, 0.05)
		m.Capability.Coding = 0.93
		m.Capability.ToolUse = 0.86
		m.Capability.Freshness = 0.92
		m.Artifacts.VLLM, m.Artifacts.AWQ = true, true
	case strings.Contains(name, "codestral"):
		setBenchmarks(m, 0.80, 0.76, 0.93, 0.50, 0.08, 0.05)
		m.Capability.Coding, m.Capability.ToolUse = 0.95, 0.82
		m.Capability.Freshness = 0.90
		m.Artifacts.VLLM, m.Artifacts.AWQ = true, true
	case strings.Contains(name, "mixtral:8x7b"):
		setBenchmarks(m, 0.92, 0.90, 0.72, 0.52, 0.08, 0.05)
		m.Capability.ToolUse, m.Capability.Reasoning = 0.80, 0.90
		m.Capability.Freshness = 0.84
		m.Artifacts.VLLM, m.Artifacts.GPTQ = true, true
		// Mixtral 8x7B routes to 2 of 8 experts per token, ~13B active.
		m.ActiveParameters = 13.0
	case strings.Contains(name, "mistral-small"):
		setBenchmarks(m, 0.88, 0.84, 0.74, 0.64, 0.08, 0.05)
		m.Capability.ToolUse = 0.82
		m.Capability.Freshness = 0.90
		m.Artifacts.VLLM, m.Artifacts.AWQ = true, true
	case strings.Contains(name, "gemma3:27b"):
		setBenchmarks(m, 0.91, 0.88, 0.74, 0.56, 0.10, 0.91)
		m.Capability.Multilingual, m.Capability.Vision = 0.86, 0.92
		m.Capability.Freshness = 0.95
		m.Artifacts.VLLM, m.Artifacts.AWQ = true, true
	case strings.Contains(name, "gemma3:12b"):
		setBenchmarks(m, 0.82, 0.78, 0.66, 0.72, 0.10, 0.86)
		m.Capability.Multilingual, m.Capability.Vision = 0.84, 0.88
		m.Capability.Freshness = 0.95
		m.Artifacts.VLLM, m.Artifacts.AWQ = true, true
	case strings.Contains(name, "gemma3:4b"):
		setBenchmarks(m, 0.70, 0.66, 0.58, 0.93, 0.08, 0.74)
		m.Capability.Multilingual, m.Capability.Vision = 0.80, 0.76
		m.Capability.Freshness = 0.95
		m.Artifacts.VLLM, m.Artifacts.AWQ = true, true
	case strings.Contains(name, "phi4-mini"):
		setBenchmarks(m, 0.66, 0.70, 0.54, 0.92, 0.05, 0.02)
		m.Capability.Reasoning = 0.72
		m.Capability.Freshness = 0.94
	case strings.Contains(name, "phi4"):
		setBenchmarks(m, 0.82, 0.88, 0.62, 0.66, 0.06, 0.04)
		m.Capability.Reasoning = 0.89
		m.Capability.Freshness = 0.94
		m.Artifacts.VLLM, m.Artifacts.AWQ = true, true
	case strings.Contains(name, "llama3.2-vision"):
		setBenchmarks(m, 0.78, 0.76, 0.60, 0.54, 0.06, 0.93)
		m.Capability.Vision, m.Capability.LongContext = 0.95, 1.0
		m.Capability.Freshness = 0.93
		m.Artifacts.VLLM, m.Artifacts.AWQ = true, true
	case strings.Contains(name, "qwen2.5-vl"):
		setBenchmarks(m, 0.74, 0.72, 0.58, 0.50, 0.06, 0.95)
		m.Capability.Vision, m.Capability.Multilingual = 0.98, 0.92
		m.Capability.Freshness = 0.92
		m.Artifacts.VLLM, m.Artifacts.AWQ = true, true
	case strings.Contains(name, "nomic-embed-text-v1.5"):
		setBenchmarks(m, 0.22, 0.18, 0.16, 0.96, 0.99, 0.02)
		m.Capability.Embedding, m.Capability.Evidence = 0.99, 0.92
		m.Capability.Freshness = 0.86
	case strings.Contains(name, "bge-m3"):
		setBenchmarks(m, 0.20, 0.16, 0.14, 0.78, 0.96, 0.02)
		m.Capability.Embedding, m.Capability.Multilingual, m.Capability.Evidence = 0.97, 0.95, 0.90
		m.Capability.Freshness = 0.82
	case strings.Contains(name, "nomic-embed-text"):
		setBenchmarks(m, 0.18, 0.14, 0.12, 0.82, 0.93, 0.02)
		m.Capability.Embedding, m.Capability.Evidence = 0.94, 0.88
		m.Capability.Freshness = 0.80
	default:
		setBenchmarks(m, 0.62, 0.60, 0.58, 0.60, 0.10, 0.08)
		if m.Source == "huggingface" {
			m.Capability.Evidence = 0.52
			m.Artifacts.Inferred = true
			m.Artifacts.Ollama = false
			m.Artifacts.OfficialQuant = false
			m.Artifacts.TrustedPublisher = m.Artifacts.OfficialRepo
		}
	}

	if m.Source == "huggingface" && !m.Artifacts.OfficialRepo {
		m.Capability.Evidence -= 0.18
		m.Artifacts.Inferred = true
	}
	if strings.Contains(name, "unsloth") || strings.Contains(name, "bartowski") || strings.Contains(name, "hugging-quants") || strings.Contains(name, "ggml-org") {
		m.Capability.Evidence -= 0.10
		m.Artifacts.Inferred = true
	}
	if m.Capability.Evidence < 0.25 {
		m.Capability.Evidence = 0.25
	}
}

func setBenchmarks(m *Model, overall, reasoning, coding, fast, embedding, vision float64) {
	m.Capability.Benchmarks[CatBestOverall] = overall
	m.Capability.Benchmarks[CatReasoning] = reasoning
	m.Capability.Benchmarks[CatCoding] = coding
	m.Capability.Benchmarks[CatFast] = fast
	m.Capability.Benchmarks[CatEmbeddings] = embedding
	m.Capability.Benchmarks[CatVision] = vision
}

func normalizeContext(ctx int) float64 {
	switch {
	case ctx >= 131072:
		return 1.0
	case ctx >= 65536:
		return 0.92
	case ctx >= 32768:
		return 0.84
	case ctx >= 16384:
		return 0.74
	case ctx >= 8192:
		return 0.64
	default:
		return 0.48
	}
}

func isOfficialURL(url string) bool {
	parts := strings.Split(strings.TrimPrefix(url, "https://huggingface.co/"), "/")
	if len(parts) == 0 {
		return false
	}
	return isOfficialHFNamespace(parts[0])
}

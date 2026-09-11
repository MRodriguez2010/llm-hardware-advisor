package models

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

const RecommendedRefreshInterval = 24 * time.Hour
const HardStaleAfter = 7 * 24 * time.Hour

type Database struct {
	Models       []Model   `json:"models"`
	LastUpdated  time.Time `json:"last_updated"`
	LastAttempt  time.Time `json:"last_attempt,omitempty"`
	LastSuccess  time.Time `json:"last_success,omitempty"`
	RefreshError string    `json:"refresh_error,omitempty"`
	cacheDir     string
}

func NewDatabase() *Database {
	home, _ := os.UserHomeDir()
	cacheDir := filepath.Join(home, ".llm-recommender")
	return NewDatabaseWithCacheDir(cacheDir)
}

func NewDatabaseWithCacheDir(cacheDir string) *Database {
	return &Database{cacheDir: cacheDir}
}

func (db *Database) CachePath() string {
	return filepath.Join(db.cacheDir, "models.json")
}

func (db *Database) Load() error {
	if err := os.MkdirAll(db.cacheDir, 0o700); err != nil {
		return err
	}

	if err := db.loadFromCache(); err == nil && len(db.Models) > 0 {
		return nil
	}

	db.loadDefaults()
	return nil
}

func (db *Database) Update(verbose bool) error {
	return db.updateFrom(fetchHuggingFaceModels, func(models []Model) {
		EnrichModelsWithHFURLs(models, verbose)
		verifyTopHFArtifacts(models, verbose)
	}, verbose)
}

// Partial refreshes retain the last complete refresh timestamp and a visible error.
func (db *Database) updateFrom(fetch func() ([]Model, error), enrich func([]Model), verbose bool) error {
	if err := os.MkdirAll(db.cacheDir, 0o700); err != nil {
		return err
	}
	db.LastAttempt = time.Now()
	if verbose {
		fmt.Println("  Refreshing public Hugging Face catalog metadata...")
	}
	incoming, refreshErr := fetch()
	if len(incoming) == 0 && refreshErr == nil {
		refreshErr = errors.New("catalog returned no usable models")
	}
	existing := make(map[string]int)
	for i, m := range db.Models {
		existing[m.ID] = i
	}
	for _, m := range incoming {
		if i, ok := existing[m.ID]; ok {
			db.Models[i] = m
		} else {
			existing[m.ID] = len(db.Models)
			db.Models = append(db.Models, m)
		}
	}
	if len(incoming) > 0 {
		enrich(db.Models)
	}
	sort.Slice(db.Models, func(i, j int) bool {
		if db.Models[i].Curated != db.Models[j].Curated {
			return db.Models[i].Curated
		}
		if db.Models[i].Downloads != db.Models[j].Downloads {
			return db.Models[i].Downloads > db.Models[j].Downloads
		}
		return db.Models[i].Name < db.Models[j].Name
	})
	db.RefreshError = ""
	if refreshErr != nil {
		db.RefreshError = refreshErr.Error()
	} else {
		db.LastUpdated = time.Now()
		db.LastSuccess = db.LastUpdated
	}
	if verbose {
		fmt.Printf("  Catalog: %d models; artifact checks are best-effort.\n", len(db.Models))
	}
	return errors.Join(refreshErr, db.saveToCache())
}

func (db *Database) loadFromCache() error {
	data, err := os.ReadFile(db.CachePath())
	if err != nil {
		return err
	}
	if err := json.Unmarshal(data, db); err != nil {
		return err
	}
	for i := range db.Models {
		applyCuratedMetadata(&db.Models[i])
	}
	return nil
}

func (db *Database) saveToCache() error {
	data, err := json.MarshalIndent(db, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(db.CachePath(), data, 0o600)
}

func (db *Database) Age() time.Duration {
	if db.LastUpdated.IsZero() {
		return 1<<63 - 1
	}
	return time.Since(db.LastUpdated)
}

func (db *Database) IsStale() bool {
	return db.Age() > RecommendedRefreshInterval
}

func (db *Database) IsHardStale() bool {
	return db.Age() > HardStaleAfter
}

func (db *Database) SourceCounts() (curated int, dynamic int) {
	for _, m := range db.Models {
		if m.Curated {
			curated++
		} else {
			dynamic++
		}
	}
	return curated, dynamic
}

type ollamaModelEntry struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	Tags        []string
}

// bundledOllamaModels is an offline seed catalog, not a live Ollama library query.
func bundledOllamaModels() []Model {

	knownModels := []struct {
		name       string
		params     float64
		ctx        int
		categories []Category
		license    string
		desc       string
		hfURL      string
	}{
		{"llama3.1:8b", 8, 131072, []Category{CatBestOverall, CatReasoning}, "Llama 3.1", "Meta's Llama 3.1 8B - excellent general-purpose model", "https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct"},
		{"llama3.1:70b", 70, 131072, []Category{CatBestOverall, CatReasoning}, "Llama 3.1", "Meta's Llama 3.1 70B - top-tier large model", "https://huggingface.co/meta-llama/Llama-3.1-70B-Instruct"},
		{"llama3.2:1b", 1.2, 131072, []Category{CatFast}, "Llama 3.2", "Meta's Llama 3.2 1B - ultra-lightweight", "https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct"},
		{"llama3.2:3b", 3.2, 131072, []Category{CatFast, CatBestOverall}, "Llama 3.2", "Meta's Llama 3.2 3B - fast and capable", "https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct"},
		{"llama3.3:70b", 70, 131072, []Category{CatBestOverall, CatReasoning}, "Llama 3.3", "Meta's Llama 3.3 70B - latest flagship", "https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct"},
		{"qwen3:8b", 8, 40960, []Category{CatBestOverall, CatReasoning}, "Apache 2.0", "Alibaba's Qwen 3 8B - strong reasoning", "https://huggingface.co/Qwen/Qwen3-8B"},
		{"qwen3:14b", 14, 40960, []Category{CatBestOverall, CatReasoning}, "Apache 2.0", "Alibaba's Qwen 3 14B - balanced performance", "https://huggingface.co/Qwen/Qwen3-14B"},
		{"qwen3:30b", 30, 40960, []Category{CatBestOverall, CatReasoning}, "Apache 2.0", "Alibaba's Qwen 3 30B A3B - hybrid-friendly MoE reasoning", "https://huggingface.co/Qwen/Qwen3-30B-A3B"},
		{"qwen3:32b", 32, 40960, []Category{CatReasoning, CatBestOverall}, "Apache 2.0", "Alibaba's Qwen 3 32B - reasoning powerhouse", "https://huggingface.co/Qwen/Qwen3-32B"},
		{"qwen3:4b", 4, 40960, []Category{CatFast, CatBestOverall}, "Apache 2.0", "Alibaba's Qwen 3 4B - efficient and quick", "https://huggingface.co/Qwen/Qwen3-4B"},
		{"qwen2.5-coder:7b", 7, 32768, []Category{CatCoding}, "Apache 2.0", "Qwen 2.5 Coder 7B - specialized for code", "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct"},
		{"qwen2.5-coder:14b", 14, 32768, []Category{CatCoding}, "Apache 2.0", "Qwen 2.5 Coder 14B - advanced code model", "https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct"},
		{"qwen2.5-coder:32b", 32, 32768, []Category{CatCoding}, "Apache 2.0", "Qwen 2.5 Coder 32B - top code model", "https://huggingface.co/Qwen/Qwen2.5-Coder-32B-Instruct"},
		{"deepseek-r1:7b", 7, 65536, []Category{CatReasoning}, "MIT", "DeepSeek R1 7B - chain-of-thought reasoning", "https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"},
		{"deepseek-r1:14b", 14, 65536, []Category{CatReasoning}, "MIT", "DeepSeek R1 14B - strong reasoning model", "https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"},
		{"deepseek-r1:32b", 32, 65536, []Category{CatReasoning, CatBestOverall}, "MIT", "DeepSeek R1 32B - excellent deep reasoning", "https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"},
		{"deepseek-r1:70b", 70, 65536, []Category{CatReasoning}, "MIT", "DeepSeek R1 70B - top-tier reasoning", "https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B"},
		{"deepseek-coder-v2:16b", 16, 65536, []Category{CatCoding}, "MIT", "DeepSeek Coder v2 16B - coding specialist", "https://huggingface.co/deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct"},
		{"mistral:7b", 7, 32768, []Category{CatBestOverall, CatFast}, "Apache 2.0", "Mistral 7B - fast and versatile", "https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3"},
		{"mistral-small:24b", 24, 32768, []Category{CatBestOverall}, "Apache 2.0", "Mistral Small 24B - balanced performance", "https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501"},
		{"mixtral:8x7b", 47, 32768, []Category{CatBestOverall, CatReasoning}, "Apache 2.0", "Mixtral 8x7B MoE - hybrid-friendly high capability", "https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1"},
		{"codestral:22b", 22, 32768, []Category{CatCoding}, "MNPL", "Codestral 22B - Mistral's code model", "https://huggingface.co/mistralai/Codestral-22B-v0.1"},
		{"devstral:24b", 24, 131072, []Category{CatCoding}, "Apache 2.0", "Devstral 24B - agentic coding", "https://huggingface.co/mistralai/Devstral-Small-2505"},
		{"qwen2.5-vl:7b", 7, 32768, []Category{CatVision}, "Apache 2.0", "Qwen2.5 VL 7B - practical local multimodal vision", "https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct"},
		{"llama3.2-vision:11b", 11, 131072, []Category{CatVision}, "Llama 3.2", "Llama 3.2 Vision 11B - long-context multimodal", "https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct"},
		{"gemma3:4b", 4, 32768, []Category{CatFast}, "Gemma", "Google Gemma 3 4B - lightweight", "https://huggingface.co/google/gemma-3-4b-it"},
		{"gemma3:12b", 12, 32768, []Category{CatBestOverall, CatVision}, "Gemma", "Google Gemma 3 12B - balanced multimodal model", "https://huggingface.co/google/gemma-3-12b-it"},
		{"gemma3:27b", 27, 131072, []Category{CatBestOverall, CatReasoning, CatVision}, "Gemma", "Google Gemma 3 27B - capable large multimodal model", "https://huggingface.co/google/gemma-3-27b-it"},
		{"phi4:14b", 14, 16384, []Category{CatBestOverall, CatReasoning}, "MIT", "Microsoft Phi-4 14B - efficient reasoning", "https://huggingface.co/microsoft/phi-4"},
		{"phi4-mini:3.8b", 3.8, 8192, []Category{CatFast}, "MIT", "Microsoft Phi-4 Mini - ultra-fast", "https://huggingface.co/microsoft/Phi-4-mini-instruct"},
		{"command-r:35b", 35, 131072, []Category{CatReasoning, CatBestOverall}, "CC-BY-NC", "Cohere Command R 35B - RAG optimized", "https://huggingface.co/CohereForAI/c4ai-command-r-v01"},
		{"starcoder2:7b", 7, 16384, []Category{CatCoding}, "BigCode", "StarCoder2 7B - code generation", "https://huggingface.co/bigcode/starcoder2-7b"},
		{"starcoder2:15b", 15, 16384, []Category{CatCoding}, "BigCode", "StarCoder2 15B - advanced code generation", "https://huggingface.co/bigcode/starcoder2-15b"},
		{"granite3.2:8b", 8, 131072, []Category{CatBestOverall, CatCoding}, "Apache 2.0", "IBM Granite 3.2 8B - enterprise grade", "https://huggingface.co/ibm-granite/granite-3.2-8b-instruct"},
		{"granite-code:8b", 8, 8192, []Category{CatCoding}, "Apache 2.0", "IBM Granite Code 8B - code specialist", "https://huggingface.co/ibm-granite/granite-8b-code-instruct"},
		{"smollm2:1.7b", 1.7, 8192, []Category{CatFast}, "Apache 2.0", "SmolLM2 1.7B - tiny and fast", "https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct"},
		{"tinyllama:1.1b", 1.1, 2048, []Category{CatFast}, "Apache 2.0", "TinyLlama 1.1B - minimal resources", "https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0"},
		{"nomic-embed-text:137m", 0.137, 8192, []Category{CatEmbeddings}, "Apache 2.0", "Nomic Embed - compact local retrieval model", "https://huggingface.co/nomic-ai/nomic-embed-text-v1"},
		{"nomic-embed-text-v1.5", 0.137, 8192, []Category{CatEmbeddings}, "Apache 2.0", "Nomic Embed Text v1.5 - strong local retrieval baseline", "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5"},
		{"bge-m3:567m", 0.567, 8192, []Category{CatEmbeddings}, "MIT", "BGE M3 - multilingual dense retrieval and reranking", "https://huggingface.co/BAAI/bge-m3"},
	}

	var models []Model
	for _, km := range knownModels {
		m := BuildCuratedModel("ollama:", km.name, km.params, km.ctx, km.categories, km.license, km.desc, km.hfURL)
		models = append(models, m)
	}

	return models
}

type hfModelResponse struct {
	ID           string   `json:"id"`
	ModelID      string   `json:"modelId"`
	Author       string   `json:"author"`
	Downloads    int      `json:"downloads"`
	Likes        int      `json:"likes"`
	Tags         []string `json:"tags"`
	LibraryName  string   `json:"library_name"`
	PipelineTag  string   `json:"pipeline_tag"`
	LastModified string   `json:"lastModified"`
}

func fetchHuggingFaceModels() ([]Model, error) {
	client := &http.Client{Timeout: 20 * time.Second}

	queries := []string{
		"https://huggingface.co/api/models?sort=trendingScore&direction=-1&limit=50&full=true&config=true&pipeline_tag=text-generation",
		"https://huggingface.co/api/models?sort=downloads&direction=-1&limit=50&full=true&config=true&pipeline_tag=text-generation",
		"https://huggingface.co/api/models?sort=likes&direction=-1&limit=40&full=true&config=true&pipeline_tag=text-generation",
		"https://huggingface.co/api/models?sort=downloads&direction=-1&limit=30&full=true&config=true&pipeline_tag=feature-extraction",
		"https://huggingface.co/api/models?sort=downloads&direction=-1&limit=30&full=true&config=true&pipeline_tag=sentence-similarity",
		"https://huggingface.co/api/models?sort=downloads&direction=-1&limit=30&full=true&config=true&pipeline_tag=image-text-to-text",
		"https://huggingface.co/api/models?sort=downloads&direction=-1&limit=30&full=true&config=true&pipeline_tag=visual-question-answering",
		"https://huggingface.co/api/models?search=qwen&sort=downloads&direction=-1&limit=20&full=true&config=true",
		"https://huggingface.co/api/models?search=deepseek&sort=downloads&direction=-1&limit=20&full=true&config=true",
		"https://huggingface.co/api/models?search=gemma&sort=downloads&direction=-1&limit=20&full=true&config=true",
		"https://huggingface.co/api/models?search=llama&sort=downloads&direction=-1&limit=20&full=true&config=true",
		"https://huggingface.co/api/models?search=mistral&sort=downloads&direction=-1&limit=20&full=true&config=true",
		"https://huggingface.co/api/models?search=embedding&sort=downloads&direction=-1&limit=20&full=true&config=true",
		"https://huggingface.co/api/models?search=vision-instruct&sort=downloads&direction=-1&limit=20&full=true&config=true",
	}

	return fetchHFQueries(client, queries)
}

func fetchHFQueries(client *http.Client, queries []string) ([]Model, error) {
	successes := 0
	seen := make(map[string]bool)
	var models []Model

	for _, url := range queries {
		req, err := http.NewRequest("GET", url, nil)
		if err != nil {
			continue
		}
		req.Header.Set("User-Agent", "github.com/MRodriguez2010/llm-hardware-advisor/1.0")

		resp, err := client.Do(req)
		if err != nil {
			continue
		}

		if resp.StatusCode != 200 {
			_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 8<<20))
			resp.Body.Close()
			continue
		}

		body, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
		resp.Body.Close()
		if err != nil {
			continue
		}

		var entries []hfModelResponse
		if err := json.Unmarshal(body, &entries); err != nil {
			continue
		}

		successes++
		for _, e := range entries {
			if seen[e.ID] {
				continue
			}

			params := guessParamsFromName(e.ID)
			cats := classifyModel(e.ID, e.Tags)
			if params <= 0 || len(cats) == 0 {
				continue
			}
			seen[e.ID] = true

			lastModified, _ := time.Parse(time.RFC3339, e.LastModified)
			m := Model{
				ID:             "hf:" + e.ID,
				Name:           e.ID,
				Family:         strings.Split(e.ID, "/")[0],
				Parameters:     params,
				ContextWindow:  inferContextWindow(e.ID, e.Tags),
				Categories:     cats,
				Quants:         EstimateQuants(params),
				License:        "",
				Source:         "huggingface",
				Curated:        false,
				Author:         e.Author,
				Downloads:      e.Downloads,
				LibraryName:    e.LibraryName,
				LastModified:   lastModified,
				Description:    describeHFModel(e, cats),
				HuggingFaceURL: "https://huggingface.co/" + e.ID,
			}
			applyCuratedMetadata(&m)
			models = append(models, m)
		}
	}

	if successes != len(queries) {
		return models, fmt.Errorf("catalog refresh incomplete: %d of %d queries succeeded", successes, len(queries))
	}
	if len(models) == 0 {
		return nil, errors.New("catalog returned no usable models")
	}
	return models, nil
}

func inferContextWindow(name string, tags []string) int {
	combined := strings.ToLower(name + " " + strings.Join(tags, " "))
	switch {
	case strings.Contains(combined, "131072") || strings.Contains(combined, "128k") || strings.Contains(combined, "131k"):
		return 131072
	case strings.Contains(combined, "65536") || strings.Contains(combined, "64k"):
		return 65536
	case strings.Contains(combined, "32768") || strings.Contains(combined, "32k"):
		return 32768
	case strings.Contains(combined, "16384") || strings.Contains(combined, "16k"):
		return 16384
	case strings.Contains(combined, "8192") || strings.Contains(combined, "8k"):
		return 8192
	default:
		return 32768
	}
}

func describeHFModel(e hfModelResponse, cats []Category) string {
	labels := make([]string, 0, len(cats))
	for _, cat := range cats {
		labels = append(labels, string(cat))
	}
	author := e.Author
	if author == "" {
		author = strings.Split(e.ID, "/")[0]
	}
	return fmt.Sprintf("Hub-discovered model by %s with %d downloads and %d likes, tagged for %s", author, e.Downloads, e.Likes, strings.Join(labels, ", "))
}

var parameterPattern = regexp.MustCompile(`(?i)(?:^|[-_: /])([0-9]+(?:\.[0-9]+)?)([bm])(?:$|[-_:. /])`)

// Name-derived parameter counts are estimates. Unlabelled models are skipped.
func guessParamsFromName(name string) float64 {
	lower := strings.ToLower(name)
	if strings.Contains(lower, "mixtral-8x7b") {
		return 47
	}
	if strings.Contains(lower, "mixtral-8x22b") {
		return 141
	}
	match := parameterPattern.FindStringSubmatch(name)
	if match == nil {
		return 0
	}
	value, _ := strconv.ParseFloat(match[1], 64)
	if strings.EqualFold(match[2], "m") {
		value /= 1000
	}
	return value
}

func classifyModel(name string, tags []string) []Category {
	nameLower := strings.ToLower(name)
	seen := make(map[Category]bool)
	var cats []Category
	add := func(cat Category) {
		if !seen[cat] {
			seen[cat] = true
			cats = append(cats, cat)
		}
	}

	isCoding := false
	isReasoning := false
	isFast := false

	for _, tag := range tags {
		tagLower := strings.ToLower(tag)
		if strings.Contains(tagLower, "code") {
			isCoding = true
		}
		if strings.Contains(tagLower, "vision") {
			add(CatVision)
		}
		if strings.Contains(tagLower, "embed") || strings.Contains(tagLower, "sentence-transformers") {
			add(CatEmbeddings)
		}
	}

	if strings.Contains(nameLower, "code") || strings.Contains(nameLower, "coder") || strings.Contains(nameLower, "starcoder") || strings.Contains(nameLower, "codestral") || strings.Contains(nameLower, "devstral") {
		isCoding = true
	}
	if strings.Contains(nameLower, "r1") || strings.Contains(nameLower, "reason") || strings.Contains(nameLower, "think") || strings.Contains(nameLower, "command-r") {
		isReasoning = true
	}
	if strings.Contains(nameLower, "embed") || strings.Contains(nameLower, "bge-") || strings.Contains(nameLower, "retrieval") || strings.Contains(nameLower, "e5-") {
		add(CatEmbeddings)
	}
	if strings.Contains(nameLower, "vision") || strings.Contains(nameLower, "-vl") || strings.Contains(nameLower, "multimodal") {
		add(CatVision)
	}

	params := guessParamsFromName(nameLower)
	if params > 0 && params <= 4 {
		isFast = true
	}

	if isCoding {
		add(CatCoding)
	}
	if isReasoning {
		add(CatReasoning)
	}
	if isFast {
		add(CatFast)
	}
	if !isCoding && !isReasoning && !isFast && len(cats) == 0 {
		add(CatBestOverall)
	}

	return cats
}

func (db *Database) loadDefaults() {
	db.Models = bundledOllamaModels()
	db.LastUpdated = time.Time{}
	db.LastSuccess = time.Time{}
	db.LastAttempt = time.Time{}
	db.RefreshError = ""
}

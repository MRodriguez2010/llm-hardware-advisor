package models

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// HFModelInfo represents the model information from Hugging Face API
type HFModelInfo struct {
	ModelID     string   `json:"id"`
	Author      string   `json:"author"`
	Name        string   `json:"model-id"`
	Private     bool     `json:"private"`
	Downloads   int      `json:"downloads"`
	Likes       int      `json:"likes"`
	Tags        []string `json:"tags"`
	LibraryName string   `json:"library_name,omitempty"`
	PipelineTag string   `json:"pipeline_tag,omitempty"`
	Sha         string   `json:"sha"`
}

// FetchModelURL fetches the Hugging Face URL for a given model name
func FetchModelURL(modelName string) (string, error) {
	// Clean the model name
	modelName = strings.TrimSpace(modelName)

	// If it already looks like a full HF path, construct the URL
	if strings.Contains(modelName, "/") {
		return "https://huggingface.co/" + modelName, nil
	}

	// Try to search for the model
	client := &http.Client{Timeout: 10 * time.Second}

	// Search query
	searchURL := fmt.Sprintf("https://huggingface.co/api/models?search=%s&limit=5", modelName)

	req, err := http.NewRequest("GET", searchURL, nil)
	if err != nil {
		return "", err
	}
	req.Header.Set("User-Agent", "github.com/MRodriguez2010/llm-hardware-advisor/1.0")

	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	if resp.StatusCode != 200 {
		return "", fmt.Errorf("HuggingFace API returned status %d", resp.StatusCode)
	}

	body, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return "", err
	}

	var models []HFModelInfo
	if err := json.Unmarshal(body, &models); err != nil {
		return "", err
	}

	// Try to find the best match
	modelNameLower := strings.ToLower(modelName)
	for _, m := range models {
		if strings.ToLower(m.ModelID) == modelNameLower ||
			strings.Contains(strings.ToLower(m.ModelID), modelNameLower) {
			return "https://huggingface.co/" + m.ModelID, nil
		}
	}

	if len(models) > 0 {
		// Return the first result as a best guess
		return "https://huggingface.co/" + models[0].ModelID, nil
	}

	return "", fmt.Errorf("model not found on HuggingFace")
}

// EnrichModelsWithHFURLs attempts to fetch missing HuggingFace URLs for models
func EnrichModelsWithHFURLs(models []Model, verbose bool) {
	client := &http.Client{Timeout: 5 * time.Second}
	enriched := 0

	for i := range models {
		m := &models[i]

		// Skip if already has a URL
		if m.HuggingFaceURL != "" {
			continue
		}

		// Skip non-HuggingFace sources unless it's a well-known model
		if m.Source != "huggingface" && m.Source != "ollama" {
			continue
		}

		if verbose {
			fmt.Printf("  Fetching URL for %s...\n", m.Name)
		}

		// For Ollama models, try to find the corresponding HF model
		modelQuery := m.Name
		if m.Source == "ollama" {
			// Remove version tags for better search
			parts := strings.Split(m.Name, ":")
			if len(parts) > 0 {
				modelQuery = parts[0]
			}

			// Map some known Ollama names to HF repos
			knownMappings := map[string]string{
				"llama3.1":          "meta-llama/Llama-3.1",
				"llama3.2":          "meta-llama/Llama-3.2",
				"llama3.3":          "meta-llama/Llama-3.3",
				"qwen3":             "Qwen/Qwen3",
				"qwen2.5-coder":     "Qwen/Qwen2.5-Coder",
				"deepseek-r1":       "deepseek-ai/DeepSeek-R1",
				"deepseek-coder-v2": "deepseek-ai/DeepSeek-Coder-V2",
				"mistral":           "mistralai/Mistral",
				"mixtral":           "mistralai/Mixtral",
				"codestral":         "mistralai/Codestral",
				"gemma3":            "google/gemma-3",
				"phi4":              "microsoft/phi-4",
				"phi4-mini":         "microsoft/Phi-4-mini",
				"command-r":         "CohereForAI/c4ai-command-r",
				"starcoder2":        "bigcode/starcoder2",
				"granite3.2":        "ibm-granite/granite-3.2",
				"granite-code":      "ibm-granite/granite",
				"smollm2":           "HuggingFaceTB/SmolLM2",
				"tinyllama":         "TinyLlama/TinyLlama",
			}

			for prefix, hfPrefix := range knownMappings {
				if strings.HasPrefix(modelQuery, prefix) {
					modelQuery = hfPrefix
					break
				}
			}
		}

		// Try to fetch the URL
		url, err := FetchModelURL(modelQuery)
		if err == nil && url != "" {
			m.HuggingFaceURL = url
			enriched++
		}

		// Rate limiting
		time.Sleep(100 * time.Millisecond)
	}

	if verbose && enriched > 0 {
		fmt.Printf("  Enriched %d models with HuggingFace URLs\n", enriched)
	}

	_ = client // Keep for potential future use
}

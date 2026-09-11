package models

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"sort"
	"strings"
	"time"
)

const maxHFArtifactChecksPerRefresh = 60

type hfTreeEntry struct {
	Type string `json:"type"`
	Path string `json:"path"`
}

type hfPage[T any] struct {
	Items      []T
	NextCursor string
}

func verifyTopHFArtifacts(models []Model, verbose bool) {
	type candidate struct {
		idx      int
		priority int
	}

	var candidates []candidate
	for i := range models {
		m := &models[i]
		if m.Source != "huggingface" {
			continue
		}
		if m.Artifacts.RepoTreeChecked {
			continue
		}
		if _, _, ok := hfRepoParts(m); !ok {
			continue
		}
		priority := m.Downloads
		if m.Artifacts.OfficialRepo {
			priority += 500000
		}
		if m.Artifacts.TrustedPublisher {
			priority += 200000
		}
		if m.HasCategory(CatBestOverall) || m.HasCategory(CatReasoning) || m.HasCategory(CatCoding) {
			priority += 250000
		}
		candidates = append(candidates, candidate{idx: i, priority: priority})
	}

	sort.Slice(candidates, func(i, j int) bool {
		return candidates[i].priority > candidates[j].priority
	})
	if len(candidates) > maxHFArtifactChecksPerRefresh {
		candidates = candidates[:maxHFArtifactChecksPerRefresh]
	}

	checked := 0
	verified := 0
	for _, c := range candidates {
		if verifyHFRepoArtifacts(&models[c.idx]) {
			verified++
		}
		checked++
		time.Sleep(125 * time.Millisecond)
	}

	if verbose && checked > 0 {
		fmt.Printf("  Verified repo artifacts for %d Hugging Face models (%d with direct artifact evidence)\n", checked, verified)
	}
}

func verifyHFRepoArtifacts(m *Model) bool {
	namespace, repo, ok := hfRepoParts(m)
	if !ok {
		return false
	}

	entries, ok := fetchHFRepoTree(namespace, repo)
	if !ok {
		return false
	}

	m.Artifacts.RepoTreeChecked = true
	found := false
	for _, entry := range entries {
		if entry.Type != "file" {
			continue
		}
		path := strings.ToLower(entry.Path)
		switch {
		case strings.HasSuffix(path, ".gguf"):
			m.Artifacts.GGUF = true
			m.Artifacts.LlamaCPP = true
			found = true
		case strings.Contains(path, "awq") && strings.HasSuffix(path, ".safetensors"):
			m.Artifacts.AWQ = true
			m.Artifacts.VLLM = true
			found = true
		case strings.Contains(path, "gptq") && strings.HasSuffix(path, ".safetensors"):
			m.Artifacts.GPTQ = true
			found = true
		case strings.HasSuffix(path, ".exl2") || strings.Contains(path, "exl2"):
			m.Artifacts.EXL2 = true
			found = true
		case strings.HasSuffix(path, ".safetensors"):
			m.Artifacts.VLLM = true
			found = true
		case strings.HasSuffix(path, "modelfile") || strings.Contains(path, "ollama"):
			m.Artifacts.Ollama = true
		}
	}

	if found {
		m.Artifacts.Inferred = false
		m.Capability.Evidence += 0.08
		if m.Capability.Evidence > 0.95 {
			m.Capability.Evidence = 0.95
		}
	}

	if isOfficialHFNamespace(namespace) {
		m.Artifacts.OfficialRepo = true
		m.Artifacts.TrustedPublisher = true
	}
	if isTrustedQuantNamespace(namespace) {
		m.Artifacts.OfficialQuant = true
		m.Artifacts.TrustedPublisher = true
	}
	if strings.EqualFold(namespace, m.Author) && m.Author != "" {
		m.Artifacts.TrustedPublisher = true
	}

	if m.Artifacts.OfficialQuant && !m.Artifacts.OfficialRepo {
		m.Capability.Evidence += 0.03
	}

	if m.Artifacts.TrustedPublisher && m.Capability.Evidence < 0.88 {
		m.Capability.Evidence += 0.04
		if m.Capability.Evidence > 0.88 {
			m.Capability.Evidence = 0.88
		}
	}

	return found
}

func hfRepoParts(m *Model) (namespace string, repo string, ok bool) {
	if strings.Count(m.Name, "/") == 1 {
		parts := strings.SplitN(m.Name, "/", 2)
		return parts[0], parts[1], true
	}
	if m.HuggingFaceURL == "" {
		return "", "", false
	}
	u, err := url.Parse(m.HuggingFaceURL)
	if err != nil {
		return "", "", false
	}
	parts := strings.Split(strings.Trim(u.Path, "/"), "/")
	if len(parts) < 2 {
		return "", "", false
	}
	return parts[0], parts[1], true
}

func isOfficialHFNamespace(namespace string) bool {
	namespace = strings.ToLower(namespace)
	official := []string{
		"qwen", "deepseek-ai", "google", "meta-llama", "microsoft", "mistralai",
		"cohereforai", "bigcode", "ibm-granite", "nomic-ai", "baai", "jinaai",
	}
	for _, v := range official {
		if namespace == v {
			return true
		}
	}
	return false
}

func isTrustedQuantNamespace(namespace string) bool {
	namespace = strings.ToLower(namespace)
	trusted := []string{"unsloth", "bartowski", "hugging-quants", "ggml-org", "lmstudio-community", "mlx-community", "second-state"}
	for _, v := range trusted {
		if namespace == v {
			return true
		}
	}
	return false
}

func fetchHFRepoTree(namespace, repo string) ([]hfTreeEntry, bool) {
	client := &http.Client{Timeout: 20 * time.Second}
	baseURL := fmt.Sprintf("https://huggingface.co/api/models/%s/%s/tree/main/", url.PathEscape(namespace), url.PathEscape(repo))
	cursor := ""
	var out []hfTreeEntry
	for page := 0; page < 6; page++ {
		pageData, ok := fetchHFRepoTreePage(client, baseURL, cursor)
		if !ok {
			return nil, false
		}
		out = append(out, pageData.Items...)
		if pageData.NextCursor == "" {
			return out, true
		}
		cursor = pageData.NextCursor
		time.Sleep(75 * time.Millisecond)
	}
	return out, true
}

func fetchHFRepoTreePage(client *http.Client, baseURL, cursor string) (hfPage[hfTreeEntry], bool) {
	values := url.Values{}
	values.Set("recursive", "true")
	values.Set("limit", "1000")
	if cursor != "" {
		values.Set("cursor", cursor)
	}
	endpoint := baseURL + "?" + values.Encode()
	req, err := http.NewRequest(http.MethodGet, endpoint, nil)
	if err != nil {
		return hfPage[hfTreeEntry]{}, false
	}
	req.Header.Set("User-Agent", "github.com/MRodriguez2010/llm-hardware-advisor/1.0")
	resp, err := client.Do(req)
	if err != nil {
		return hfPage[hfTreeEntry]{}, false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 8<<20))
		return hfPage[hfTreeEntry]{}, false
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return hfPage[hfTreeEntry]{}, false
	}
	var entries []hfTreeEntry
	if err := json.Unmarshal(body, &entries); err != nil {
		return hfPage[hfTreeEntry]{}, false
	}
	nextCursor := parseNextCursor(resp.Header.Get("Link"))
	return hfPage[hfTreeEntry]{Items: entries, NextCursor: nextCursor}, true
}

func parseNextCursor(linkHeader string) string {
	if linkHeader == "" {
		return ""
	}
	parts := strings.Split(linkHeader, ",")
	for _, part := range parts {
		part = strings.TrimSpace(part)
		if !strings.Contains(part, `rel="next"`) {
			continue
		}
		start := strings.Index(part, "<")
		end := strings.Index(part, ">")
		if start == -1 || end == -1 || end <= start+1 {
			continue
		}
		u, err := url.Parse(part[start+1 : end])
		if err != nil {
			continue
		}
		return u.Query().Get("cursor")
	}
	return ""
}

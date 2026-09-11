package output

import (
	"fmt"
	"strings"
	"time"

	"github.com/MRodriguez2010/llm-hardware-advisor/pkg/hardware"
	"github.com/MRodriguez2010/llm-hardware-advisor/pkg/recommender"
)

func RenderTable(hw *hardware.Info, results []recommender.CategoryResult, dbSize int, lastUpdated time.Time) string {
	var sb strings.Builder

	width := 88
	border := strings.Repeat("=", width)
	thin := strings.Repeat("-", width)

	sb.WriteString("\n" + border + "\n")
	sb.WriteString(centerText("LLM Model Recommender", width) + "\n")
	sb.WriteString(border + "\n\n")

	sb.WriteString("[HARDWARE DETECTED]\n")
	sb.WriteString(hw.Summary())
	sb.WriteString("\n")
	sb.WriteString(fmt.Sprintf("  Models in DB: %d (updated %s)\n", dbSize, lastUpdated.Format("2006-01-02 15:04")))
	sb.WriteString("\n" + thin + "\n")
	sb.WriteString(centerText("RECOMMENDATIONS", width) + "\n")
	sb.WriteString(thin + "\n")

	for _, cat := range results {
		sb.WriteString(fmt.Sprintf("\n[%s]\n", strings.ToUpper(cat.Label)))
		if len(cat.Items) == 0 {
			sb.WriteString("  No models fit your hardware for this category.\n")
			continue
		}

		for rank, rec := range cat.Items {
			name := rec.DisplayName()
			sourceLabel := "Dynamic"
			if rec.Model.Curated {
				sourceLabel = "Curated"
			}
			freshnessLabel := "cache only"
			if !rec.Model.LastModified.IsZero() {
				freshnessLabel = "hub metadata verified"
			}
			artifactLabel := "artifact inference"
			if rec.Model.Curated {
				artifactLabel = "curated metadata"
			} else if rec.Model.Artifacts.RepoTreeChecked {
				artifactLabel = "repo tree checked"
			}
			sb.WriteString(fmt.Sprintf("\n  %d. %s (%s)\n", rank+1, name, rec.Quant.Label))
			sb.WriteString(fmt.Sprintf("     Chosen for : %s | Confidence: %s\n", rec.WhyChosen, rec.Confidence))
			sb.WriteString(fmt.Sprintf("     Parameters : %.1fB | Context: %dk | Goal: %s\n", rec.Model.Parameters, rec.Model.ContextWindow/1000, rec.Goal))
			sb.WriteString(fmt.Sprintf("     Runs on    : %s (%s) | Memory: %.1f GB / %.1f GB %s\n", rec.RunsOn, rec.Profile, rec.MemNeededGB, rec.MemAvailGB, rec.FitIcon()))
			sb.WriteString(fmt.Sprintf("     Runtime    : %s | Compatible: %s\n", rec.PreferredRuntime, strings.Join(rec.CompatibleRuntimes, ", ")))
			sb.WriteString(fmt.Sprintf("     Evidence   : %s | Freshness source: %s | Artifact source: %s\n", sourceLabel, freshnessLabel, artifactLabel))
			speedLine := fmt.Sprintf("     Speed      : %s (%s) | Quality: %.0f%%", rec.SpeedEst, rec.SpeedTier, rec.Quant.Quality*100)
			if rec.Profile == "HYBRID_GPU_RAM" && rec.VRAMCoverage > 0 {
				speedLine += fmt.Sprintf(" | VRAM coverage: %.0f%%", rec.VRAMCoverage*100)
			}
			sb.WriteString(speedLine + "\n")
			if rec.UXWarning != "" {
				sb.WriteString(fmt.Sprintf("     Heads-up   : %s\n", rec.UXWarning))
			}
			sb.WriteString(fmt.Sprintf("     Metrics    : capability %.0f%% | deployability %.0f%% | freshness %.0f%% | hardware %.0f%% | evidence %.0f%%\n", rec.CapabilityScore*100, rec.DeployabilityScore*100, rec.FreshnessScore*100, rec.HardwareFitScore*100, rec.EvidenceScore*100))
			sb.WriteString(fmt.Sprintf("     Compare    : %s\n", rec.Comparison))
			sb.WriteString(fmt.Sprintf("     Install    : %s\n", rec.InstallCommand))
			if rec.Model.Description != "" {
				sb.WriteString(fmt.Sprintf("     Info       : %s\n", rec.Model.Description))
			}
			if rec.Model.License != "" {
				sb.WriteString(fmt.Sprintf("     License    : %s\n", rec.Model.License))
			}
			if url := rec.Model.DownloadURL(); url != "" {
				sb.WriteString(fmt.Sprintf("     Download   : %s\n", url))
			}
		}
	}

	sb.WriteString("\n" + border + "\n")
	sb.WriteString(centerText("Run with --json for machine-readable output", width) + "\n")
	sb.WriteString(border + "\n")
	return sb.String()
}

func RenderJSON(hw *hardware.Info, results []recommender.CategoryResult) string {
	var sb strings.Builder
	sb.WriteString("{\n")
	sb.WriteString(fmt.Sprintf("  \"hardware\": {\n"))
	sb.WriteString(fmt.Sprintf("    \"os\": \"%s\",\n", hw.OS))
	sb.WriteString(fmt.Sprintf("    \"arch\": \"%s\",\n", hw.Arch))
	sb.WriteString(fmt.Sprintf("    \"cpu\": \"%s\",\n", hw.CPU.Model))
	sb.WriteString(fmt.Sprintf("    \"cpu_cores\": %d,\n", hw.CPU.Cores))
	sb.WriteString(fmt.Sprintf("    \"cpu_threads\": %d,\n", hw.CPU.Threads))
	sb.WriteString(fmt.Sprintf("    \"ram_gb\": %.1f,\n", float64(hw.Memory.TotalBytes)/(1024*1024*1024)))
	sb.WriteString(fmt.Sprintf("    \"gpu_count\": %d,\n", len(hw.GPUs)))
	sb.WriteString(fmt.Sprintf("    \"total_vram_gb\": %.1f\n", float64(hw.TotalVRAMBytes())/(1024*1024*1024)))
	sb.WriteString("  },\n")
	sb.WriteString("  \"recommendations\": {\n")
	for ci, cat := range results {
		sb.WriteString(fmt.Sprintf("    \"%s\": [\n", cat.Category))
		for ri, rec := range cat.Items {
			sb.WriteString("      {\n")
			sb.WriteString(fmt.Sprintf("        \"model\": \"%s\",\n", rec.Model.Name))
			sb.WriteString(fmt.Sprintf("        \"goal\": \"%s\",\n", rec.Goal))
			sb.WriteString(fmt.Sprintf("        \"parameters_b\": %.1f,\n", rec.Model.Parameters))
			sb.WriteString(fmt.Sprintf("        \"quantization\": \"%s\",\n", rec.Quant.Label))
			sb.WriteString(fmt.Sprintf("        \"runs_on\": \"%s\",\n", rec.RunsOn))
			sb.WriteString(fmt.Sprintf("        \"profile\": \"%s\",\n", rec.Profile))
			sb.WriteString(fmt.Sprintf("        \"curated\": %t,\n", rec.Model.Curated))
			sb.WriteString(fmt.Sprintf("        \"author\": \"%s\",\n", rec.Model.Author))
			sb.WriteString(fmt.Sprintf("        \"downloads\": %d,\n", rec.Model.Downloads))
			sb.WriteString(fmt.Sprintf("        \"repo_tree_checked\": %t,\n", rec.Model.Artifacts.RepoTreeChecked))
			sb.WriteString(fmt.Sprintf("        \"preferred_runtime\": \"%s\",\n", rec.PreferredRuntime))
			sb.WriteString(fmt.Sprintf("        \"compatible_runtimes\": %q,\n", strings.Join(rec.CompatibleRuntimes, ",")))
			sb.WriteString(fmt.Sprintf("        \"memory_needed_gb\": %.1f,\n", rec.MemNeededGB))
			sb.WriteString(fmt.Sprintf("        \"memory_available_gb\": %.1f,\n", rec.MemAvailGB))
			sb.WriteString(fmt.Sprintf("        \"speed\": \"%s\",\n", rec.SpeedEst))
			sb.WriteString(fmt.Sprintf("        \"speed_tok_per_sec\": %.2f,\n", rec.SpeedTokPerSec))
			sb.WriteString(fmt.Sprintf("        \"speed_tier\": \"%s\",\n", rec.SpeedTier))
			sb.WriteString(fmt.Sprintf("        \"ux_warning\": \"%s\",\n", escapeJSON(rec.UXWarning)))
			sb.WriteString(fmt.Sprintf("        \"vram_coverage\": %.2f,\n", rec.VRAMCoverage))
			sb.WriteString(fmt.Sprintf("        \"quality\": %.2f,\n", rec.Quant.Quality))
			sb.WriteString(fmt.Sprintf("        \"capability_score\": %.2f,\n", rec.CapabilityScore))
			sb.WriteString(fmt.Sprintf("        \"deployability_score\": %.2f,\n", rec.DeployabilityScore))
			sb.WriteString(fmt.Sprintf("        \"hardware_fit_score\": %.2f,\n", rec.HardwareFitScore))
			sb.WriteString(fmt.Sprintf("        \"freshness_score\": %.2f,\n", rec.FreshnessScore))
			sb.WriteString(fmt.Sprintf("        \"evidence_score\": %.2f,\n", rec.EvidenceScore))
			sb.WriteString(fmt.Sprintf("        \"confidence\": \"%s\",\n", rec.Confidence))
			sb.WriteString(fmt.Sprintf("        \"why_chosen\": \"%s\",\n", rec.WhyChosen))
			sb.WriteString(fmt.Sprintf("        \"comparison\": \"%s\",\n", rec.Comparison))
			sb.WriteString(fmt.Sprintf("        \"install_command\": \"%s\",\n", rec.InstallCommand))
			sb.WriteString(fmt.Sprintf("        \"score\": %.2f,\n", rec.Score))
			sb.WriteString(fmt.Sprintf("        \"last_modified\": \"%s\",\n", rec.Model.LastModified.Format(time.RFC3339)))
			sb.WriteString(fmt.Sprintf("        \"huggingface_url\": \"%s\"\n", rec.Model.DownloadURL()))
			comma := ","
			if ri == len(cat.Items)-1 {
				comma = ""
			}
			sb.WriteString(fmt.Sprintf("      }%s\n", comma))
		}
		comma := ","
		if ci == len(results)-1 {
			comma = ""
		}
		sb.WriteString(fmt.Sprintf("    ]%s\n", comma))
	}
	sb.WriteString("  }\n")
	sb.WriteString("}\n")
	return sb.String()
}

func escapeJSON(s string) string {
	s = strings.ReplaceAll(s, "\\", "\\\\")
	s = strings.ReplaceAll(s, "\"", "\\\"")
	return s
}

func centerText(text string, width int) string {
	if len(text) >= width {
		return text
	}
	pad := (width - len(text)) / 2
	return strings.Repeat(" ", pad) + text
}

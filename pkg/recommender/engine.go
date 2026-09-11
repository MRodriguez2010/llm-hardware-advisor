package recommender

import (
	"fmt"
	"math"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/MRodriguez2010/llm-hardware-advisor/pkg/hardware"
	"github.com/MRodriguez2010/llm-hardware-advisor/pkg/models"
)

type Goal string

const (
	GoalBalanced    Goal = "balanced"
	GoalQuality     Goal = "quality"
	GoalSpeed       Goal = "speed"
	GoalCoding      Goal = "coding"
	GoalLowMemory   Goal = "low-memory"
	GoalLongContext Goal = "long-context"
)

type Recommendation struct {
	Model               *models.Model
	Quant               *models.Quant
	RunsOn              string
	Profile             string
	Goal                Goal
	FitsInVRAM          bool
	FitsInRAM           bool
	Score               float64
	CapabilityScore     float64
	DeployabilityScore  float64
	HardwareFitScore    float64
	FreshnessScore      float64
	EvidenceScore       float64
	ResponsivenessScore float64
	Confidence          string
	WhyChosen           string
	Comparison          string
	ComparisonGood      string
	ComparisonTradeoff  string
	ComparisonWeakness  string
	SpeedEst            string
	SpeedTokPerSec      float64
	SpeedTier           string
	UXWarning           string
	PreferredRuntime    string
	CompatibleRuntimes  []string
	InstallCommand      string
	MemNeededGB         float64
	MemAvailGB          float64
	VRAMUsedGB          float64
	VRAMCoverage        float64
	Headroom            float64
}

type CategoryResult struct {
	Category models.Category
	Label    string
	Items    []Recommendation
}

type Engine struct {
	HW   *hardware.Info
	DB   *models.Database
	Goal Goal
}

func New(hw *hardware.Info, db *models.Database, goal Goal) *Engine {
	if goal == "" {
		goal = GoalBalanced
	}
	return &Engine{HW: hw, DB: db, Goal: goal}
}

func (e *Engine) Recommend() []CategoryResult {
	var results []CategoryResult

	for _, cat := range models.CategoryOrder {
		label := models.CategoryLabels[cat]
		items := e.recommendForCategory(cat)
		results = append(results, CategoryResult{
			Category: cat,
			Label:    label,
			Items:    items,
		})
	}

	return results
}

func (e *Engine) recommendForCategory(cat models.Category) []Recommendation {
	vramGB := bytesToGB(e.HW.TotalVRAMBytes())
	ramGB := bytesToGB(e.HW.RAMForInference())
	hasGPU := e.HW.HasGPU()
	profileBias := determineProfileBias(e.HW)

	var recs []Recommendation
	for i := range e.DB.Models {
		m := &e.DB.Models[i]
		if !m.HasCategory(cat) {
			continue
		}
		rec := e.evaluateModel(cat, m, vramGB, ramGB, hasGPU, profileBias)
		if rec != nil {
			recs = append(recs, *rec)
		}
	}

	// Embeddings are short-request / batch workloads where end-user perceived
	// latency is not the dominant concern. For interactive categories, apply a
	// responsiveness-first filter so the top pick is always something the user
	// will actually enjoy using.
	if cat != models.CatEmbeddings {
		recs = applyResponsivenessFloor(recs, e.Goal)
	}

	sort.Slice(recs, func(i, j int) bool {
		if recs[i].Score == recs[j].Score {
			return recs[i].EvidenceScore > recs[j].EvidenceScore
		}
		return recs[i].Score > recs[j].Score
	})

	limit := 4
	if cat == models.CatEmbeddings || cat == models.CatVision {
		limit = 3
	}
	if len(recs) < limit {
		limit = len(recs)
	}
	recs = recs[:limit]
	for i := range recs {
		recs[i].Comparison, recs[i].ComparisonGood, recs[i].ComparisonTradeoff, recs[i].ComparisonWeakness = comparisonInsights(recs, i)
	}
	return recs
}

func (e *Engine) evaluateModel(cat models.Category, m *models.Model, vramGB, ramGB float64, hasGPU bool, profileBias string) *Recommendation {
	var candidates []Recommendation
	if hasGPU {
		if q := bestQuantForMode(m, vramGB, "GPU_ONLY"); q != nil {
			candidates = append(candidates, e.buildRecommendation(cat, m, q, "GPU", "GPU_ONLY", vramGB, vramGB, vramGB, hasGPU, profileBias))
		}
		if q := bestQuantForMode(m, ramGB, "HYBRID_GPU_RAM"); q != nil {
			candidates = append(candidates, e.buildRecommendation(cat, m, q, "GPU+RAM", "HYBRID_GPU_RAM", ramGB, ramGB, vramGB, hasGPU, profileBias))
		}
	}
	if q := bestQuantForMode(m, ramGB, "CPU_HIGH_RAM"); q != nil {
		candidates = append(candidates, e.buildRecommendation(cat, m, q, "CPU", "CPU_HIGH_RAM", ramGB, ramGB, vramGB, hasGPU, profileBias))
	}
	if len(candidates) == 0 {
		return nil
	}
	best := candidates[0]
	for _, c := range candidates[1:] {
		if c.Score > best.Score {
			best = c
		}
	}
	return &best
}

func (e *Engine) buildRecommendation(cat models.Category, m *models.Model, q *models.Quant, runsOn, profile string, capacityGB, memAvailGB, vramGB float64, hasGPU bool, profileBias string) Recommendation {
	needed := memoryNeededForProfile(q, profile)
	headroom := 0.0
	if memAvailGB > 0 {
		headroom = (memAvailGB - needed) / memAvailGB * 100
	}

	// Realistic throughput model aware of VRAM coverage and MoE active params.
	tps, tier := estimateSpeedRealistic(m, q, profile, vramGB, e.HW.CPU.Threads)
	speedLabel := formatSpeed(tps)
	vramUsed, vramCoverage := vramUsageForProfile(q, profile, vramGB)

	responsiveness := responsivenessScore(tps)
	capability := capabilityScore(cat, m, e.Goal)
	deployability := deployabilityScore(m, q, profile, capacityGB, needed, hasGPU, profileBias, e.HW.CPU.Threads, e.Goal, tps, vramCoverage)
	freshness := freshnessScore(m)
	hardwareFit := hardwareFitScore(profile, capacityGB, needed, profileBias, vramCoverage)
	evidence := evidenceScore(m)
	final := finalScore(capability, deployability, freshness, hardwareFit, evidence, responsiveness, e.Goal)
	final = applyDynamicEvidenceGate(final, m, evidence)
	// Hard gate: a pick that would actually feel broken to the user must not
	// surface at the top of a category, even if capability is high.
	final = applyResponsivenessGate(final, cat, tps, e.Goal)
	preferredRuntime, compatibleRuntimes := chooseRuntime(m, profile, e.Goal)
	installCommand := installCommandFor(m, q, preferredRuntime, e.HW.OS)
	uxWarning := uxWarningText(tps, profile, vramCoverage, cat)

	return Recommendation{
		Model:               m,
		Quant:               q,
		RunsOn:              runsOn,
		Profile:             profile,
		Goal:                e.Goal,
		FitsInVRAM:          profile == "GPU_ONLY",
		FitsInRAM:           true,
		Score:               final,
		CapabilityScore:     capability,
		DeployabilityScore:  deployability,
		HardwareFitScore:    hardwareFit,
		FreshnessScore:      freshness,
		EvidenceScore:       evidence,
		ResponsivenessScore: responsiveness,
		Confidence:          confidenceLabel(final, freshness, evidence, m.Artifacts.Inferred),
		WhyChosen:           reasonLabel(cat, profile, e.Goal, m, q, capability, deployability),
		SpeedEst:            speedLabel,
		SpeedTokPerSec:      tps,
		SpeedTier:           tier,
		UXWarning:           uxWarning,
		PreferredRuntime:    preferredRuntime,
		CompatibleRuntimes:  compatibleRuntimes,
		InstallCommand:      installCommand,
		MemNeededGB:         needed,
		MemAvailGB:          memAvailGB,
		VRAMUsedGB:          vramUsed,
		VRAMCoverage:        vramCoverage,
		Headroom:            headroom,
	}
}

func determineProfileBias(hw *hardware.Info) string {
	vramGB := bytesToGB(hw.TotalVRAMBytes())
	ramGB := bytesToGB(hw.RAMForInference())
	if hw.HasGPU() && vramGB >= 16 {
		return "GPU_ONLY"
	}
	// Mid-VRAM (12-16 GB) with plenty of RAM: hybrid is reasonable for small
	// spill; below 12 GB we prefer models that actually fit the GPU rather
	// than pretending hybrid is free.
	if hw.HasGPU() && vramGB >= 12 && ramGB >= 48 {
		return "HYBRID_GPU_RAM"
	}
	if hw.HasGPU() && vramGB >= 6 {
		// Keep the model mostly on GPU; hybrid is an escape hatch, not the target.
		return "GPU_ONLY"
	}
	if ramGB >= 64 {
		return "CPU_HIGH_RAM"
	}
	if hw.HasGPU() {
		return "GPU_ONLY"
	}
	return "CPU_HIGH_RAM"
}

func bestQuantForMode(m *models.Model, capacityGB float64, profile string) *models.Quant {
	var best *models.Quant
	bestScore := -1.0
	for i := range m.Quants {
		q := &m.Quants[i]
		needed := memoryNeededForProfile(q, profile)
		if needed > capacityGB {
			continue
		}
		score := q.Quality*0.6 + quantDeployabilityBonus(profile, q, m)*0.25 + quantGoalBonus(q, m)*0.15
		if score > bestScore {
			best = q
			bestScore = score
		}
	}
	return best
}

func memoryNeededForProfile(q *models.Quant, profile string) float64 {
	switch profile {
	case "GPU_ONLY":
		return q.SizeGB * 1.20
	case "HYBRID_GPU_RAM":
		return q.SizeGB * 1.15
	default:
		return q.SizeGB * 1.30
	}
}

func quantDeployabilityBonus(profile string, q *models.Quant, m *models.Model) float64 {
	bonus := 0.0
	if profile == "HYBRID_GPU_RAM" {
		if q.Bits <= 6 {
			bonus += 0.30
		}
		if isMoE(m) {
			bonus += 0.20
		}
	}
	if profile == "GPU_ONLY" && q.Bits >= 8 {
		bonus += 0.18
	}
	if profile == "CPU_HIGH_RAM" && q.Bits <= 6 {
		bonus += 0.18
	}
	return math.Min(bonus, 1.0)
}

func quantGoalBonus(q *models.Quant, m *models.Model) float64 {
	bonus := 0.0
	if q.Bits <= 6 {
		bonus += 0.08
	}
	if isMoE(m) {
		bonus += 0.07
	}
	return math.Min(bonus, 1.0)
}

func capabilityScore(cat models.Category, m *models.Model, goal Goal) float64 {
	benchmark := m.BenchmarkFor(cat)
	size := parameterCapability(m.Parameters)
	context := contextCapability(m.ContextWindow)
	toolUse := m.Capability.ToolUse
	multilingual := m.Capability.Multilingual
	goalBonus := goalCapabilityBonus(cat, m, goal)
	score := benchmark*0.48 + size*0.12 + context*0.12 + toolUse*0.10 + multilingual*0.08 + goalBonus*0.10
	return round2(score)
}

func goalCapabilityBonus(cat models.Category, m *models.Model, goal Goal) float64 {
	switch goal {
	case GoalQuality:
		return math.Max(parameterCapability(m.Parameters), m.BenchmarkFor(cat))
	case GoalSpeed:
		if m.Parameters <= 4.5 {
			return 0.98
		}
		return 0.55
	case GoalCoding:
		return m.Capability.Coding
	case GoalLowMemory:
		if m.Parameters <= 4.5 {
			return 0.98
		}
		return 0.45
	case GoalLongContext:
		return m.Capability.LongContext
	default:
		return max3(m.Capability.Reasoning, m.Capability.Coding, m.Capability.LongContext)
	}
}

func parameterCapability(params float64) float64 {
	switch {
	case params >= 70:
		return 1.0
	case params >= 30:
		return 0.95
	case params >= 24:
		return 0.91
	case params >= 14:
		return 0.84
	case params >= 7:
		return 0.73
	case params >= 3:
		return 0.60
	case params >= 0.5:
		return 0.46
	default:
		return 0.36
	}
}

func contextCapability(ctx int) float64 {
	switch {
	case ctx >= 128000:
		return 1.0
	case ctx >= 64000:
		return 0.92
	case ctx >= 32000:
		return 0.84
	case ctx >= 16000:
		return 0.73
	case ctx >= 8000:
		return 0.60
	default:
		return 0.45
	}
}

func deployabilityScore(m *models.Model, q *models.Quant, profile string, capacityGB, neededGB float64, hasGPU bool, profileBias string, cpuThreads int, goal Goal, tps, vramCoverage float64) float64 {
	headroom := 0.0
	if capacityGB > 0 {
		headroom = math.Max(0, (capacityGB-neededGB)/capacityGB)
	}
	headroomScore := math.Min(headroom*1.8, 1.0)
	runtime := runtimeCompatibilityScore(m, q, profile, hasGPU)
	speed := throughputScore(tps)
	artifacts := artifactConfidence(m, profile)
	goalBoost := deployabilityGoalBoost(q, m, goal, speed)
	profileScore := 0.72
	if profile == profileBias {
		profileScore = 0.98
	}
	// Weight speed more heavily than before: a model that can't keep up with
	// the user is not "deployable" in any meaningful end-user sense.
	score := headroomScore*0.18 + runtime*0.14 + speed*0.28 + artifacts*0.16 + q.Quality*0.08 + profileScore*0.08 + goalBoost*0.08
	// For hybrid profiles, penalize when only a small fraction of weights
	// actually live in VRAM. PCIe + RAM bandwidth dominate and the model
	// feels CPU-bound in practice.
	if profile == "HYBRID_GPU_RAM" && vramCoverage < 0.5 {
		score -= (0.5 - vramCoverage) * 0.30
	}
	return round2(clamp(score))
}

func runtimeCompatibilityScore(m *models.Model, q *models.Quant, profile string, hasGPU bool) float64 {
	score := 0.62
	if q.Bits <= 8 {
		score += 0.08
	}
	if m.Artifacts.LlamaCPP || m.Artifacts.Ollama {
		score += 0.10
	}
	if m.Artifacts.VLLM {
		score += 0.08
	}
	if m.Artifacts.EXL2 || m.Artifacts.GPTQ || m.Artifacts.AWQ {
		score += 0.05
	}
	if profile == "HYBRID_GPU_RAM" {
		score += 0.08
	}
	if profile == "GPU_ONLY" && hasGPU {
		score += 0.05
	}
	if isMoE(m) {
		score += 0.04
	}
	return math.Min(score, 1.0)
}

func artifactConfidence(m *models.Model, profile string) float64 {
	score := 0.45
	if m.Artifacts.OfficialRepo {
		score += 0.18
	}
	if m.Artifacts.TrustedPublisher {
		score += 0.07
	}
	if m.Artifacts.OfficialQuant {
		score += 0.05
	}
	if m.Artifacts.Ollama {
		score += 0.10
	}
	if m.Artifacts.GGUF {
		score += 0.10
	}
	if profile == "GPU_ONLY" && (m.Artifacts.AWQ || m.Artifacts.GPTQ || m.Artifacts.EXL2 || m.Artifacts.VLLM) {
		score += 0.10
	}
	if m.Artifacts.Inferred {
		score -= 0.16
	}
	return clamp(score)
}

func deployabilityGoalBoost(q *models.Quant, m *models.Model, goal Goal, speed float64) float64 {
	switch goal {
	case GoalSpeed:
		return speed
	case GoalLowMemory:
		if q.SizeGB <= 6 {
			return 0.95
		}
		return 0.45
	case GoalQuality:
		return q.Quality
	case GoalLongContext:
		return m.Capability.LongContext
	case GoalCoding:
		return m.Capability.Coding
	default:
		return 0.70
	}
}

// throughputScore maps realistic tokens/second into a 0-1 deployability band.
// The anchors are chosen around end-user perception, not theoretical peak:
//
//	>=60 tok/s  -> feels instant
//	30-60       -> comfortable
//	12-30       -> fine for chat, slow for agents
//	6-12        -> noticeably slow
//	3-6         -> painful
//	<3          -> essentially unusable interactively
func throughputScore(tps float64) float64 {
	switch {
	case tps >= 120:
		return 1.0
	case tps >= 60:
		return 0.92
	case tps >= 30:
		return 0.80
	case tps >= 15:
		return 0.66
	case tps >= 8:
		return 0.50
	case tps >= 4:
		return 0.30
	case tps >= 2:
		return 0.15
	default:
		return 0.05
	}
}

// responsivenessScore is a user-experience signal. It is separate from the
// throughputScore used inside deployability and gets blended into the final
// score so that slow picks drop meaningfully regardless of their raw capability.
func responsivenessScore(tps float64) float64 {
	switch {
	case tps >= 40:
		return 1.0
	case tps >= 20:
		return 0.88
	case tps >= 12:
		return 0.74
	case tps >= 6:
		return 0.55
	case tps >= 3:
		return 0.30
	case tps >= 1.5:
		return 0.15
	default:
		return 0.05
	}
}

func freshnessScore(m *models.Model) float64 {
	score := m.Capability.Freshness
	if !m.LastModified.IsZero() {
		ageDays := time.Since(m.LastModified).Hours() / 24
		switch {
		case ageDays <= 14:
			score = math.Max(score, 0.96)
		case ageDays <= 45:
			score = math.Max(score, 0.88)
		case ageDays <= 120:
			score = math.Max(score, 0.76)
		default:
			score = math.Min(score, 0.64)
		}
	}
	return round2(clamp(score))
}

func evidenceScore(m *models.Model) float64 {
	score := m.Capability.Evidence
	if m.Artifacts.Inferred {
		score -= 0.12
	}
	if !m.Curated {
		score -= 0.06
	}
	if m.Artifacts.RepoTreeChecked {
		score += 0.05
	}
	if m.Artifacts.TrustedPublisher {
		score += 0.05
	}
	if m.Artifacts.OfficialQuant {
		score += 0.03
	}
	if m.Downloads >= 50000 {
		score += 0.05
	} else if m.Downloads >= 5000 {
		score += 0.02
	}
	if !m.LastModified.IsZero() {
		score += 0.03
	}
	return round2(clamp(score))
}

func hardwareFitScore(profile string, capacityGB, neededGB float64, profileBias string, vramCoverage float64) float64 {
	fit := 0.0
	if capacityGB > 0 {
		headroom := math.Max(0, (capacityGB-neededGB)/capacityGB)
		fit = math.Min(headroom*1.7, 1.0)
	}
	if profile == profileBias {
		fit += 0.10
	}
	// Hybrid with almost no VRAM coverage is not a good "fit" even if RAM is
	// plentiful: the model will be CPU-bound and slow.
	if profile == "HYBRID_GPU_RAM" {
		if vramCoverage < 0.2 {
			fit -= 0.35
		} else if vramCoverage < 0.4 {
			fit -= 0.18
		} else if vramCoverage < 0.6 {
			fit -= 0.08
		}
	}
	if fit < 0 {
		fit = 0
	}
	if fit > 1.0 {
		fit = 1.0
	}
	return round2(fit)
}

func finalScore(capability, deployability, freshness, hardwareFit, evidence, responsiveness float64, goal Goal) float64 {
	// Rebalanced to let user-perceived responsiveness matter. A gorgeous model
	// that runs at 1 tok/s is not a good default pick.
	score := capability*0.28 + deployability*0.20 + freshness*0.08 + hardwareFit*0.12 + evidence*0.12 + responsiveness*0.20
	switch goal {
	case GoalQuality:
		score += capability*0.05 + responsiveness*0.02
	case GoalSpeed:
		score += responsiveness * 0.08
	case GoalLowMemory:
		score += hardwareFit*0.04 + responsiveness*0.03
	case GoalLongContext:
		score += capability * 0.04
	case GoalCoding:
		score += capability*0.04 + responsiveness*0.02
	default:
		score += responsiveness * 0.03
	}
	return round2(math.Min(score, 1.0))
}

func applyDynamicEvidenceGate(score float64, m *models.Model, evidence float64) float64 {
	if m.Curated {
		return score
	}
	switch {
	case evidence < 0.50:
		score -= 0.14
	case evidence < 0.62:
		score -= 0.08
	case evidence < 0.72:
		score -= 0.03
	}
	if m.Artifacts.Inferred {
		score -= 0.03
	}
	if !m.Artifacts.TrustedPublisher && m.Downloads < 2000 {
		score -= 0.03
	}
	return round2(clamp(score))
}

func confidenceLabel(final, freshness, evidence float64, inferred bool) string {
	adjusted := final*0.55 + freshness*0.20 + evidence*0.25
	if inferred {
		adjusted -= 0.10
	}
	switch {
	case adjusted >= 0.90:
		return "High"
	case adjusted >= 0.78:
		return "Good"
	case adjusted >= 0.64:
		return "Moderate"
	default:
		return "Tentative"
	}
}

func reasonLabel(cat models.Category, profile string, goal Goal, m *models.Model, q *models.Quant, capability, deployability float64) string {
	if goal == GoalQuality {
		return "Best Quality"
	}
	if goal == GoalSpeed {
		return "Best Speed"
	}
	if goal == GoalLowMemory {
		return "Best Low Memory Option"
	}
	if goal == GoalLongContext {
		return "Best Long Context"
	}
	if goal == GoalCoding || cat == models.CatCoding {
		return "Best Coding"
	}
	if cat == models.CatReasoning {
		return "Best Reasoning"
	}
	if cat == models.CatEmbeddings {
		return "Best Retrieval Fit"
	}
	if cat == models.CatVision {
		return "Best Vision Fit"
	}
	if profile == "HYBRID_GPU_RAM" && deployability >= 0.80 {
		return "Best For This Hardware"
	}
	if capability >= 0.90 {
		return "Best Balanced Choice"
	}
	return fmt.Sprintf("Best deployable %s choice", q.Label)
}

func comparisonInsights(items []Recommendation, idx int) (string, string, string, string) {
	if len(items) < 2 {
		return "No runner-up comparison available yet.", "", "", ""
	}

	target := items[0]
	other := items[1]
	if idx > 0 {
		target = items[idx]
		other = items[0]
	}

	deltas := []struct {
		label string
		diff  float64
	}{
		{"capability", target.CapabilityScore - other.CapabilityScore},
		{"deployability", target.DeployabilityScore - other.DeployabilityScore},
		{"freshness", target.FreshnessScore - other.FreshnessScore},
		{"hardware fit", target.HardwareFitScore - other.HardwareFitScore},
		{"evidence", target.EvidenceScore - other.EvidenceScore},
	}

	var strengths []string
	var tradeoffs []string
	var weaknesses []string
	for _, d := range deltas {
		switch {
		case d.diff >= 0.035:
			strengths = append(strengths, d.label)
		case d.diff <= -0.07:
			weaknesses = append(weaknesses, d.label)
		case d.diff <= -0.025:
			tradeoffs = append(tradeoffs, d.label)
		}
	}

	good := ""
	amber := ""
	red := ""
	summary := ""
	if idx == 0 {
		if len(strengths) > 0 {
			good = fmt.Sprintf("Beat %s on %s.", other.DisplayName(), humanJoin(strengths))
		} else {
			good = fmt.Sprintf("Beat %s on total weighted score.", other.DisplayName())
		}
		if len(tradeoffs) > 0 {
			amber = fmt.Sprintf("Tradeoff versus %s: slightly weaker on %s.", other.DisplayName(), humanJoin(tradeoffs))
		}
		if target.EvidenceScore < 0.65 || target.FreshnessScore < 0.70 {
			var riskParts []string
			if target.EvidenceScore < 0.65 {
				riskParts = append(riskParts, "evidence depth")
			}
			if target.FreshnessScore < 0.70 {
				riskParts = append(riskParts, "freshness")
			}
			red = fmt.Sprintf("Watch-out: this pick is still weaker on %s.", humanJoin(riskParts))
		}
		summary = good
		if summary == "" {
			summary = fmt.Sprintf("Won over %s on combined score.", other.DisplayName())
		}
		return summary, good, amber, red
	}

	if len(strengths) > 0 {
		good = fmt.Sprintf("Still strong on %s versus %s.", humanJoin(strengths), other.DisplayName())
	}
	if len(tradeoffs) > 0 {
		amber = fmt.Sprintf("Tradeoff versus %s: a bit behind on %s.", other.DisplayName(), humanJoin(tradeoffs))
	}
	if len(weaknesses) > 0 {
		red = fmt.Sprintf("Real weakness versus %s: materially behind on %s.", other.DisplayName(), humanJoin(weaknesses))
	}
	if red == "" && (target.EvidenceScore < 0.60 || target.FreshnessScore < 0.68) {
		var riskParts []string
		if target.EvidenceScore < 0.60 {
			riskParts = append(riskParts, "evidence depth")
		}
		if target.FreshnessScore < 0.68 {
			riskParts = append(riskParts, "freshness")
		}
		red = fmt.Sprintf("Real weakness: lower %s than the top pick.", humanJoin(riskParts))
	}
	if good != "" {
		summary = good
	} else if amber != "" {
		summary = amber
	} else if red != "" {
		summary = red
	} else {
		summary = fmt.Sprintf("Placed below %s on combined score.", other.DisplayName())
	}
	return summary, good, amber, red
}

func chooseRuntime(m *models.Model, profile string, goal Goal) (string, []string) {
	compatible := m.SupportedRuntimes()
	preferred := "Hugging Face"
	switch {
	case m.Artifacts.Ollama && (goal == GoalBalanced || goal == GoalLowMemory):
		preferred = string(models.RuntimeOllama)
	case profile == "GPU_ONLY" && m.Artifacts.VLLM:
		preferred = string(models.RuntimeVLLM)
	case profile == "GPU_ONLY" && (m.Artifacts.EXL2 || m.Artifacts.GPTQ || m.Artifacts.AWQ):
		preferred = string(models.RuntimeExLlama)
	case m.Artifacts.LlamaCPP:
		preferred = string(models.RuntimeLlamaCPP)
	case len(compatible) > 0:
		preferred = compatible[0]
	}
	return preferred, compatible
}

func installCommandFor(m *models.Model, q *models.Quant, runtime string, osName string) string {
	name := m.Name
	ollamaName := strings.TrimPrefix(name, "ollama:")
	hfURL := m.DownloadURL()
	if !safeModelID.MatchString(ollamaName) || !safeModelID.MatchString(repoFromURL(hfURL)) {
		return "# Review the model page; no command generated for this identifier."
	}
	switch runtime {
	case string(models.RuntimeOllama):
		return ollamaBootstrapCommand(ollamaName, osName)
	case string(models.RuntimeLlamaCPP):
		return fmt.Sprintf("python3 -m pip install -U llama-cpp-python\npython3 -m llama_cpp.server --hf_model_repo_id %s --n_gpu_layers -1", repoFromURL(hfURL))
	case string(models.RuntimeVLLM):
		return fmt.Sprintf("python3 -m pip install -U vllm\nvllm serve %s --dtype auto", repoFromURL(hfURL))
	case string(models.RuntimeExLlama):
		return fmt.Sprintf("python3 -m pip install -U exllamav2\n# preferred quant: %s\n# then load repo: %s", q.Label, repoFromURL(hfURL))
	default:
		return fmt.Sprintf("open %s", hfURL)
	}
}

var safeModelID = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._:/-]*$`)

func ollamaBootstrapCommand(modelName string, osName string) string {
	if !safeModelID.MatchString(modelName) {
		return "# Invalid model identifier"
	}
	return fmt.Sprintf("# Requires an existing Ollama installation: https://ollama.com/download\nollama pull %s", modelName)
}

func repoFromURL(url string) string {
	const prefix = "https://huggingface.co/"
	if strings.HasPrefix(url, prefix) {
		return strings.TrimPrefix(url, prefix)
	}
	return url
}

func isMoE(m *models.Model) bool {
	name := strings.ToLower(m.Name)
	return strings.Contains(name, "mixtral") || strings.Contains(name, "8x") || strings.Contains(name, "moe") || strings.Contains(name, "a3b")
}

// estimateSpeedRealistic returns a heuristic tokens/second estimate for the
// given model/quant/profile, plus a user-readable tier label. It accounts for:
//   - MoE active parameters (what actually runs per token) vs total weights
//   - hybrid VRAM coverage (PCIe + RAM become the real bottleneck otherwise)
//   - quant bit-width (affects memory bandwidth demand)
//   - CPU thread count (CPU path scales with per-token bandwidth)
//
// Numbers are intentionally conservative on the hybrid/CPU paths, because the
// whole point is to stop recommending models that feel broken in practice.
func estimateSpeedRealistic(m *models.Model, q *models.Quant, profile string, vramGB float64, cpuThreads int) (float64, string) {
	activeB := m.EffectiveActiveParams()
	if activeB <= 0 {
		activeB = m.Parameters
	}
	bitFactor := float64(q.Bits) / 4.0 // heavier quants are slower to move
	if bitFactor < 0.5 {
		bitFactor = 0.5
	}

	var tps float64
	switch profile {
	case "GPU_ONLY":
		// Assume mid-range discrete GPU. Throughput roughly inverse to active
		// params scaled by quant bits.
		base := 220.0
		tps = base / (activeB * bitFactor / 2.0)
		tps = math.Max(tps, 8)
	case "HYBRID_GPU_RAM":
		needed := memoryNeededForProfile(q, profile)
		coverage := 0.0
		if needed > 0 {
			coverage = math.Min(vramGB/needed, 1.0)
		}
		// GPU path scaled by active params; CPU path scaled by active params too
		// (MoE only activates some experts per token even in hybrid).
		gpuTPS := 220.0 / (activeB * bitFactor / 2.0)
		cpuTPS := cpuHybridTPS(activeB, bitFactor, cpuThreads)
		// Harmonic blend weighted by coverage: a chain is as fast as its slowest
		// link. Even a small fraction off-GPU drags total throughput down hard.
		if coverage <= 0 {
			tps = cpuTPS
		} else if coverage >= 1 {
			tps = gpuTPS
		} else {
			// harmonic mean with weights
			tps = 1.0 / (coverage/gpuTPS + (1-coverage)/cpuTPS)
		}
		// PCIe transfer overhead per token on hybrid layers
		tps *= 0.85
		tps = math.Max(tps, 0.5)
	default: // CPU_HIGH_RAM
		tps = cpuHybridTPS(activeB, bitFactor, cpuThreads)
		tps = math.Max(tps, 0.3)
	}

	tier := speedTierLabel(tps)
	return tps, tier
}

func cpuHybridTPS(activeB, bitFactor float64, cpuThreads int) float64 {
	if cpuThreads <= 0 {
		cpuThreads = 4
	}
	// Rough ceiling: a modern 8-core desktop does ~60 tok/s on a 7B Q4 active.
	threadScale := math.Min(float64(cpuThreads)/8.0, 2.2)
	base := 55.0 * threadScale
	return base / (activeB * bitFactor / 2.0)
}

func speedTierLabel(tps float64) string {
	switch {
	case tps >= 60:
		return "Snappy"
	case tps >= 25:
		return "Comfortable"
	case tps >= 12:
		return "Usable"
	case tps >= 6:
		return "Slow"
	case tps >= 2:
		return "Painful"
	default:
		return "Unusable"
	}
}

func formatSpeed(tps float64) string {
	if tps >= 100 {
		return fmt.Sprintf("~%.0f tok/s", tps)
	}
	if tps >= 10 {
		return fmt.Sprintf("~%.1f tok/s", tps)
	}
	return fmt.Sprintf("~%.2f tok/s", tps)
}

func vramUsageForProfile(q *models.Quant, profile string, vramGB float64) (float64, float64) {
	needed := memoryNeededForProfile(q, profile)
	switch profile {
	case "GPU_ONLY":
		return needed, 1.0
	case "HYBRID_GPU_RAM":
		used := math.Min(needed, vramGB)
		coverage := 0.0
		if needed > 0 {
			coverage = math.Min(vramGB/needed, 1.0)
		}
		return used, coverage
	default:
		return 0, 0
	}
}

// applyResponsivenessGate strongly downranks picks whose realistic throughput
// lands in painful/unusable territory for interactive categories.
func applyResponsivenessGate(score float64, cat models.Category, tps float64, goal Goal) float64 {
	if cat == models.CatEmbeddings {
		return score
	}
	// Fast category has even stricter expectations.
	fastPenalty := cat == models.CatFast || goal == GoalSpeed
	switch {
	case tps < 1.5:
		score -= 0.55
	case tps < 3:
		score -= 0.40
	case tps < 5:
		score -= 0.22
	case tps < 8:
		score -= 0.10
	}
	if fastPenalty && tps < 30 {
		score -= 0.10
	}
	return round2(clamp(score))
}

// applyResponsivenessFloor ensures the top pick in a category is not dead slow
// when a clearly responsive alternative exists at a reasonable quality level.
// It reorders by moving any pick whose tps is below a usability floor behind
// picks that are above the floor, as long as the faster pick's capability is
// not catastrophically worse.
func applyResponsivenessFloor(recs []Recommendation, goal Goal) []Recommendation {
	if len(recs) < 2 {
		return recs
	}
	floor := 6.0
	if goal == GoalSpeed {
		floor = 20.0
	}
	// Find the highest-scoring pick whose tps meets the floor and whose
	// capability is within a reasonable band of the current leader.
	top := recs[0]
	if top.SpeedTokPerSec >= floor {
		return recs
	}
	for i := 1; i < len(recs); i++ {
		cand := recs[i]
		if cand.SpeedTokPerSec < floor {
			continue
		}
		// Accept if capability is within 0.12 of the slow leader. That keeps
		// big quality gaps from being silently masked, but stops painful
		// picks from being declared "best" when a fine alternative exists.
		if top.CapabilityScore-cand.CapabilityScore <= 0.12 {
			reordered := append([]Recommendation{cand}, recs[0:i]...)
			reordered = append(reordered, recs[i+1:]...)
			return reordered
		}
	}
	return recs
}

func uxWarningText(tps float64, profile string, vramCoverage float64, cat models.Category) string {
	if cat == models.CatEmbeddings {
		return ""
	}
	switch {
	case tps < 2:
		return "Expected to feel unusable on this hardware (multi-minute replies for short prompts)."
	case tps < 5:
		return "Expected to feel painfully slow. Consider a smaller or MoE model for interactive use."
	case tps < 8 && profile == "HYBRID_GPU_RAM" && vramCoverage < 0.4:
		return "Most of this model runs in RAM, not VRAM. Expect noticeable lag for chat."
	case tps < 10 && cat == models.CatFast:
		return "Slower than expected for the Fast category; pick a smaller model for background agents."
	}
	return ""
}

func bytesToGB(b uint64) float64 {
	return float64(b) / (1024 * 1024 * 1024)
}

func (r *Recommendation) FitIcon() string {
	if r.Headroom > 40 {
		return "[OK]"
	} else if r.Headroom > 10 {
		return "[OK]"
	}
	return "[TIGHT]"
}

func (r *Recommendation) DisplayName() string {
	name := r.Model.Name
	if strings.HasPrefix(name, "ollama:") {
		name = strings.TrimPrefix(name, "ollama:")
	}
	return name
}

func humanJoin(parts []string) string {
	switch len(parts) {
	case 0:
		return ""
	case 1:
		return parts[0]
	case 2:
		return parts[0] + " and " + parts[1]
	default:
		return strings.Join(parts[:len(parts)-1], ", ") + ", and " + parts[len(parts)-1]
	}
}

func round2(v float64) float64 { return math.Round(v*100) / 100 }
func clamp(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}
func max3(a, b, c float64) float64 { return math.Max(a, math.Max(b, c)) }

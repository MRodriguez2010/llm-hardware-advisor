package web

import (
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"errors"
	"fmt"
	"html/template"
	"net"
	"net/http"
	"os/exec"
	"runtime"
	"strings"
	"time"

	"github.com/MRodriguez2010/llm-hardware-advisor/pkg/hardware"
	"github.com/MRodriguez2010/llm-hardware-advisor/pkg/recommender"
)

type PageData struct {
	Hardware      HardwareData
	Results       []CategoryData
	DBSize        int
	CuratedCount  int
	DynamicCount  int
	LastUpdated   string
	RefreshStatus string
	GeneratedAt   string
	Goal          string
	ExitToken     string
}

type HardwareData struct {
	OS          string
	Arch        string
	CPU         string
	Cores       int
	Threads     int
	RAMGB       float64
	GPUs        []GPUData
	HasGPU      bool
	TotalVRAM   float64
	ModeSummary string
}

type GPUData struct {
	Name   string
	VRAMGB float64
	Vendor string
}

type CategoryData struct {
	Label string
	Items []ItemData
}

type ItemData struct {
	Rank               int
	Name               string
	Quant              string
	ParametersB        float64
	ContextK           int
	RunsOn             string
	Profile            string
	MemNeededGB        float64
	MemAvailGB         float64
	SpeedEst           string
	SpeedTier          string
	UXWarning          string
	VRAMCoveragePct    int
	ResponsivenessPct  int
	QualityPct         int
	Score              float64
	CapabilityPct      int
	DeployabilityPct   int
	FreshnessPct       int
	HardwareFitPct     int
	EvidencePct        int
	Confidence         string
	WhyChosen          string
	Comparison         string
	ComparisonGood     string
	ComparisonTradeoff string
	ComparisonWeakness string
	PreferredRuntime   string
	CompatibleRuntimes string
	InstallLabel       string
	InstallHint        string
	InstallCommand     string
	Description        string
	License            string
	SourceLabel        string
	FreshnessLabel     string
	ArtifactLabel      string
	HuggingFaceURL     string
	FitStatus          string
	IsGPU              bool
}

func openBrowser(url string) {
	var cmd *exec.Cmd
	switch runtime.GOOS {
	case "windows":
		cmd = exec.Command("rundll32", "url.dll,FileProtocolHandler", url)
	case "darwin":
		cmd = exec.Command("open", url)
	default:
		cmd = exec.Command("xdg-open", url)
	}
	_ = cmd.Start()
}

func Serve(hw *hardware.Info, results []recommender.CategoryResult, dbSize int, lastUpdated time.Time, curatedCount int, dynamicCount int, refreshStatus string, port int, launchBrowser bool) error {
	goal := string(recommender.GoalBalanced)
	if len(results) > 0 && len(results[0].Items) > 0 {
		goal = string(results[0].Items[0].Goal)
	}
	data := buildPageData(hw, results, dbSize, curatedCount, dynamicCount, lastUpdated, refreshStatus, goal)

	listener, err := net.Listen("tcp4", fmt.Sprintf("127.0.0.1:%d", port))
	if err != nil {
		return fmt.Errorf("listen on loopback: %w", err)
	}
	defer listener.Close()
	var token [32]byte
	if _, err := rand.Read(token[:]); err != nil {
		return fmt.Errorf("create shutdown token: %w", err)
	}
	data.ExitToken = hex.EncodeToString(token[:])
	shutdown := make(chan struct{}, 1)
	host := listener.Addr().String()
	handler, err := newHandler(data, host, func() {
		select {
		case shutdown <- struct{}{}:
		default:
		}
	})
	if err != nil {
		return err
	}
	url := "http://" + host
	fmt.Printf("\n  LLM Hardware Advisor: %s\n  Press Ctrl+C to quit.\n\n", url)
	server := &http.Server{Handler: handler, ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout: 10 * time.Second, WriteTimeout: 10 * time.Second,
		IdleTimeout: 30 * time.Second, MaxHeaderBytes: 16 << 10}
	serveErr := make(chan error, 1)
	go func() { serveErr <- server.Serve(listener) }()
	if launchBrowser {
		openBrowser(url)
	}
	select {
	case err := <-serveErr:
		if errors.Is(err, http.ErrServerClosed) {
			return nil
		}
		return err
	case <-shutdown:
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		return server.Shutdown(ctx)
	}
}

func newHandler(data PageData, host string, stop func()) (http.Handler, error) {
	tmpl, err := template.New("index").Parse(htmlTemplate)
	if err != nil {
		return nil, fmt.Errorf("template parse error: %w", err)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/favicon.ico", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/" {
			http.NotFound(w, r)
			return
		}
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			w.Header().Set("Allow", "GET, HEAD")
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		if r.Method == http.MethodHead {
			return
		}
		if err := tmpl.Execute(w, data); err != nil {
			http.Error(w, "render error", 500)
		}
	})
	mux.HandleFunc("/exit", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.Header().Set("Allow", "POST")
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		r.Body = http.MaxBytesReader(w, r.Body, 1024)
		if err := r.ParseForm(); err != nil || data.ExitToken == "" || subtle.ConstantTimeCompare([]byte(r.PostForm.Get("token")), []byte(data.ExitToken)) != 1 {
			http.Error(w, "invalid shutdown token", http.StatusForbidden)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		fmt.Fprint(w, `<html><body style="font-family:sans-serif;background:#111;color:#fff;display:flex;align-items:center;justify-content:center;height:100vh"><div><h1>Application Stopped</h1><p>You can close this window.</p></div></body></html>`)
		stop()
	})
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("X-Frame-Options", "DENY")
		w.Header().Set("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'")
		if r.Host != host || (r.Header.Get("Origin") != "" && r.Header.Get("Origin") != "http://"+host) || r.Header.Get("Sec-Fetch-Site") == "cross-site" {
			http.Error(w, "local requests only", http.StatusForbidden)
			return
		}
		mux.ServeHTTP(w, r)
	}), nil
}

func buildPageData(hw *hardware.Info, results []recommender.CategoryResult, dbSize int, curatedCount int, dynamicCount int, lastUpdated time.Time, refreshStatus string, goal string) PageData {
	var gpus []GPUData
	for _, g := range hw.GPUs {
		gpus = append(gpus, GPUData{Name: g.Name, VRAMGB: float64(g.VRAMBytes) / (1024 * 1024 * 1024), Vendor: g.Vendor})
	}
	hwData := HardwareData{
		OS:          hw.OS,
		Arch:        hw.Arch,
		CPU:         hw.CPU.Model,
		Cores:       hw.CPU.Cores,
		Threads:     hw.CPU.Threads,
		RAMGB:       float64(hw.Memory.TotalBytes) / (1024 * 1024 * 1024),
		GPUs:        gpus,
		HasGPU:      hw.HasGPU(),
		TotalVRAM:   float64(hw.TotalVRAMBytes()) / (1024 * 1024 * 1024),
		ModeSummary: modeSummary(hw),
	}
	var cats []CategoryData
	for _, cat := range results {
		var items []ItemData
		for i, rec := range cat.Items {
			fit := "OK"
			if rec.Headroom < 10 {
				fit = "TIGHT"
			}
			sourceLabel := "Dynamic"
			if rec.Model.Curated {
				sourceLabel = "Curated"
			}
			freshnessLabel := "No live repo timestamp"
			if !rec.Model.LastModified.IsZero() {
				freshnessLabel = "Hub metadata verified"
			}
			artifactLabel := "Artifact inference"
			if rec.Model.Curated {
				artifactLabel = "Curated metadata"
			} else if rec.Model.Artifacts.RepoTreeChecked {
				artifactLabel = "Repo tree checked"
			}
			installLabel := "Suggested install"
			installHint := ""
			if strings.Contains(rec.InstallCommand, "\n") {
				installLabel = "Install / run"
				installHint = "Review runtime requirements before using these commands."
			}
			items = append(items, ItemData{
				Rank:               i + 1,
				Name:               rec.DisplayName(),
				Quant:              rec.Quant.Label,
				ParametersB:        rec.Model.Parameters,
				ContextK:           rec.Model.ContextWindow / 1000,
				RunsOn:             rec.RunsOn,
				Profile:            rec.Profile,
				MemNeededGB:        rec.MemNeededGB,
				MemAvailGB:         rec.MemAvailGB,
				SpeedEst:           rec.SpeedEst,
				SpeedTier:          rec.SpeedTier,
				UXWarning:          rec.UXWarning,
				VRAMCoveragePct:    int(rec.VRAMCoverage * 100),
				ResponsivenessPct:  int(rec.ResponsivenessScore * 100),
				QualityPct:         int(rec.Quant.Quality * 100),
				Score:              rec.Score,
				CapabilityPct:      int(rec.CapabilityScore * 100),
				DeployabilityPct:   int(rec.DeployabilityScore * 100),
				FreshnessPct:       int(rec.FreshnessScore * 100),
				HardwareFitPct:     int(rec.HardwareFitScore * 100),
				EvidencePct:        int(rec.EvidenceScore * 100),
				Confidence:         rec.Confidence,
				WhyChosen:          rec.WhyChosen,
				Comparison:         rec.Comparison,
				ComparisonGood:     rec.ComparisonGood,
				ComparisonTradeoff: rec.ComparisonTradeoff,
				ComparisonWeakness: rec.ComparisonWeakness,
				PreferredRuntime:   rec.PreferredRuntime,
				CompatibleRuntimes: strings.Join(rec.CompatibleRuntimes, ", "),
				InstallLabel:       installLabel,
				InstallHint:        installHint,
				InstallCommand:     rec.InstallCommand,
				Description:        rec.Model.Description,
				License:            rec.Model.License,
				SourceLabel:        sourceLabel,
				FreshnessLabel:     freshnessLabel,
				ArtifactLabel:      artifactLabel,
				HuggingFaceURL:     rec.Model.DownloadURL(),
				FitStatus:          fit,
				IsGPU:              rec.RunsOn != "CPU",
			})
		}
		cats = append(cats, CategoryData{Label: cat.Label, Items: items})
	}
	return PageData{Hardware: hwData, Results: cats, DBSize: dbSize, CuratedCount: curatedCount, DynamicCount: dynamicCount, LastUpdated: displayUpdated(lastUpdated), RefreshStatus: refreshStatus, GeneratedAt: time.Now().Format("2006-01-02 15:04:05"), Goal: goal}
}

func modeSummary(hw *hardware.Info) string {
	vram := float64(hw.TotalVRAMBytes()) / (1024 * 1024 * 1024)
	ram := float64(hw.RAMForInference()) / (1024 * 1024 * 1024)
	if hw.HasGPU() && ram >= 64 && vram <= 12 {
		return "Hybrid Inference System"
	}
	if hw.HasGPU() && vram >= 16 {
		return "GPU-First Workstation"
	}
	if hw.HasGPU() {
		return "Mixed GPU/CPU Inference System"
	}
	if ram >= 64 {
		return "High-RAM CPU Inference System"
	}
	return "CPU-Only Inference System"
}

const htmlTemplate = `<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0"><title>LLM Hardware Advisor</title>
<style>
:root{--bg:#0f1117;--surface:#1a1d27;--surface2:#21253a;--surface3:#171a24;--border:#2e3450;--accent:#6c8ef7;--green:#34d399;--yellow:#fbbf24;--red:#f87171;--text:#e2e8f0;--muted:#8892aa}
*{box-sizing:border-box} body{margin:0;font-family:Segoe UI,system-ui;background:var(--bg);color:var(--text)}
header{padding:1.5rem 2rem;border-bottom:1px solid var(--border);background:linear-gradient(135deg,#1a1d27,#161929)}
.container{max-width:1440px;margin:0 auto;padding:2rem}.card,.hw{background:var(--surface);border:1px solid var(--border);border-radius:14px}.hw{padding:1.25rem;margin-bottom:2rem}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:1rem}.label{color:var(--muted);font-size:.72rem;text-transform:uppercase;letter-spacing:.08em}.value{font-weight:600;overflow-wrap:anywhere}.mode{display:inline-block;margin-top:.75rem;padding:.35rem .7rem;border-radius:999px;background:rgba(108,142,247,.12);color:var(--accent);border:1px solid rgba(108,142,247,.25)}.refresh{display:inline-block;margin-left:.6rem;margin-top:.75rem;padding:.35rem .7rem;border-radius:999px;background:rgba(52,211,153,.10);color:var(--green);border:1px solid rgba(52,211,153,.2)}
.section{margin-bottom:2rem}.section h2{font-size:.78rem;color:var(--muted);text-transform:uppercase;letter-spacing:.14em;margin-bottom:1rem}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:1rem;align-items:start}.card{padding:1.35rem 1rem 1rem;position:relative;min-width:0;overflow:hidden}.rank{position:absolute;top:.2rem;left:12px;background:var(--surface2);border:1px solid var(--border);border-radius:999px;padding:.15rem .6rem;font-size:.72rem;line-height:1}.chips span{display:inline-block;margin:0 .35rem .5rem 0;padding:.18rem .55rem;border-radius:999px;border:1px solid var(--border);background:var(--surface2);font-size:.72rem}.good{color:var(--green)}.warn{color:var(--yellow)}.stats{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.6rem;margin:.8rem 0}.metricbar{display:grid;grid-template-columns:repeat(auto-fit,minmax(78px,1fr));gap:.45rem;margin:.9rem 0}.pill{background:var(--surface2);border:1px solid var(--border);border-radius:10px;padding:.45rem;min-width:0}.pill small{display:block;color:var(--muted);text-transform:uppercase;font-size:.62rem}.pill strong{display:block;margin-top:.15rem}.desc{color:var(--muted);font-size:.84rem;margin:.45rem 0;overflow-wrap:anywhere}.comparison-stack{display:grid;gap:.55rem;margin:.75rem 0}.insight{font-size:.84rem;padding:.7rem .8rem;border-radius:10px;border:1px solid var(--border);line-height:1.45;overflow-wrap:anywhere}.insight.good{background:rgba(52,211,153,.08);border-color:rgba(52,211,153,.28);color:#baf7df}.insight.tradeoff{background:rgba(251,191,36,.09);border-color:rgba(251,191,36,.28);color:#ffe7a3}.insight.weakness{background:rgba(248,113,113,.08);border-color:rgba(248,113,113,.24);color:#ffd0d0}.compare-label,.install-label{display:block;font-size:.68rem;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin-bottom:.3rem}.install{margin:.7rem 0}.install pre{margin:0;background:var(--surface3);border:1px solid var(--border);border-radius:10px;padding:.8rem;overflow:auto}.install code{white-space:pre-wrap;word-break:break-word;color:#dbe7ff;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.83rem}.footer{display:flex;justify-content:space-between;align-items:flex-end;gap:.8rem;margin-top:.9rem;padding-top:.8rem;border-top:1px solid rgba(136,146,170,.18)}.meta-badges{display:flex;flex-wrap:wrap;gap:.45rem;min-width:0}.meta-badge{display:inline-block;padding:.22rem .55rem;border-radius:999px;border:1px solid var(--border);background:var(--surface2);color:var(--muted);font-size:.72rem;max-width:100%;overflow-wrap:anywhere}.btn{display:inline-block;background:#ff6f00;color:#fff;padding:.45rem .8rem;border-radius:8px;text-decoration:none;flex:0 0 auto}.exit{position:fixed;right:20px;top:20px;background:#c62828;color:#fff;border:none;border-radius:8px;padding:.7rem 1rem;cursor:pointer}
@media (max-width:1100px){.cards{grid-template-columns:repeat(auto-fit,minmax(380px,1fr))}}
@media (max-width:720px){header{padding:1.25rem 1rem}.container{padding:1rem}.cards{grid-template-columns:1fr}.stats{grid-template-columns:1fr}.footer{flex-direction:column;align-items:stretch}.btn{text-align:center}}
</style></head>
<body><form method="post" action="/exit"><input type="hidden" name="token" value="{{.ExitToken}}"><button class="exit" type="submit">Exit</button></form>
<header><h1>LLM Hardware Advisor</h1><div style="color:var(--muted)">Goal: {{.Goal}} · heuristic estimates, not measured benchmarks · generated {{.GeneratedAt}}</div></header>
<div class="container">
<div class="hw"><div class="grid"><div><div class="label">Platform</div><div class="value">{{.Hardware.OS}} / {{.Hardware.Arch}}</div></div><div><div class="label">CPU</div><div class="value">{{.Hardware.CPU}}</div><div style="color:var(--muted)">{{.Hardware.Cores}} cores / {{.Hardware.Threads}} threads</div></div><div><div class="label">RAM</div><div class="value">{{printf "%.1f" .Hardware.RAMGB}} GB</div></div><div><div class="label">GPU</div>{{if .Hardware.HasGPU}}{{range .Hardware.GPUs}}<div class="value">{{.Name}} · {{printf "%.1f" .VRAMGB}} GB</div>{{end}}{{else}}<div class="value">CPU only</div>{{end}}</div></div><div class="mode">{{.Hardware.ModeSummary}}</div><div class="refresh">{{.RefreshStatus}}</div><div style="margin-top:.75rem;color:var(--muted)">Models in DB: {{.DBSize}} · Curated: {{.CuratedCount}} · Dynamic: {{.DynamicCount}} · Last updated: {{.LastUpdated}}</div></div>
{{range .Results}}<div class="section"><h2>{{.Label}}</h2>{{if .Items}}<div class="cards">{{range .Items}}<div class="card"><div class="rank">#{{.Rank}}</div><div style="display:flex;justify-content:space-between;gap:1rem"><div><div style="font-size:1.05rem;font-weight:700">{{.Name}}</div><div class="desc">{{.Description}}</div></div><div><span class="chips"><span>{{.Quant}}</span></span></div></div><div class="chips"><span>{{.WhyChosen}}</span><span class="good">{{.Confidence}} heuristic confidence</span><span>{{.PreferredRuntime}}</span></div><div class="stats"><div><div class="label">Parameters</div><div class="value">{{printf "%.1f" .ParametersB}}B</div></div><div><div class="label">Context</div><div class="value">{{.ContextK}}k</div></div><div><div class="label">Runs On</div><div class="value">{{.RunsOn}} ({{.Profile}})</div></div><div><div class="label">Memory</div><div class="value">{{printf "%.1f" .MemNeededGB}} / {{printf "%.1f" .MemAvailGB}} GB {{if eq .FitStatus "OK"}}<span class="good">OK</span>{{else}}<span class="warn">Tight</span>{{end}}</div></div><div><div class="label">Estimated speed</div><div class="value">{{.SpeedEst}} <span class="chips" style="margin-left:.25rem"><span>{{.SpeedTier}}</span></span></div></div><div><div class="label">Compatible</div><div class="value">{{.CompatibleRuntimes}}</div></div></div><div class="metricbar"><div class="pill"><small>Capability</small><strong>{{.CapabilityPct}}%</strong></div><div class="pill"><small>Deployability</small><strong>{{.DeployabilityPct}}%</strong></div><div class="pill"><small>Freshness</small><strong>{{.FreshnessPct}}%</strong></div><div class="pill"><small>Hardware Fit</small><strong>{{.HardwareFitPct}}%</strong></div><div class="pill"><small>Evidence</small><strong>{{.EvidencePct}}%</strong></div></div>{{if .UXWarning}}<div class="insight weakness" style="margin-top:.5rem"><span class="compare-label">Heads-up</span>{{.UXWarning}}</div>{{end}}<div class="comparison-stack">{{if .ComparisonGood}}<div class="insight good"><span class="compare-label">Why it wins</span>{{.ComparisonGood}}</div>{{end}}{{if .ComparisonTradeoff}}<div class="insight tradeoff"><span class="compare-label">Tradeoff</span>{{.ComparisonTradeoff}}</div>{{end}}{{if .ComparisonWeakness}}<div class="insight weakness"><span class="compare-label">Actual weakness</span>{{.ComparisonWeakness}}</div>{{end}}{{if and (eq .ComparisonGood "") (eq .ComparisonTradeoff "") (eq .ComparisonWeakness "")}}<div class="insight"><span class="compare-label">Comparison</span>{{.Comparison}}</div>{{end}}</div><div class="install"><span class="install-label">{{.InstallLabel}}</span>{{if .InstallHint}}<div class="desc" style="margin:.1rem 0 .45rem 0">{{.InstallHint}}</div>{{end}}<pre><code>{{.InstallCommand}}</code></pre></div><div class="footer"><div class="meta-badges"><span class="meta-badge">License: {{.License}}</span><span class="meta-badge">{{.SourceLabel}}</span><span class="meta-badge">{{.FreshnessLabel}}</span><span class="meta-badge">{{.ArtifactLabel}}</span></div>{{if .HuggingFaceURL}}<a class="btn" href="{{.HuggingFaceURL}}" target="_blank" rel="noopener">Open model</a>{{end}}</div></div>{{end}}</div>{{else}}<div style="color:var(--muted)">No models fit this category.</div>{{end}}</div>{{end}}
</div></body></html>`

func displayUpdated(t time.Time) string {
	if t.IsZero() {
		return "Bundled catalog; no live refresh"
	}
	return t.Format("2006-01-02 15:04")
}

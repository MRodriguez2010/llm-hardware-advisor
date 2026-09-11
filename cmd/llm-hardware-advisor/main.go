package main

import (
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/MRodriguez2010/llm-hardware-advisor/pkg/hardware"
	"github.com/MRodriguez2010/llm-hardware-advisor/pkg/models"
	"github.com/MRodriguez2010/llm-hardware-advisor/pkg/output"
	"github.com/MRodriguez2010/llm-hardware-advisor/pkg/recommender"
	"github.com/MRodriguez2010/llm-hardware-advisor/pkg/web"
)

func main() {
	cli := flag.Bool("cli", false, "Print results to terminal instead of opening the web UI")
	jsonOutput := flag.Bool("json", false, "Output results as JSON (implies --cli)")
	skipUpdate := flag.Bool("skip-update", false, "Skip online model database update")
	verbose := flag.Bool("verbose", false, "Show detailed progress")
	goal := flag.String("goal", string(recommender.GoalBalanced), "Recommendation goal: balanced|quality|speed|coding|low-memory|long-context")
	cacheDir := flag.String("cache-dir", "", "Override the local metadata cache directory")
	noBrowser := flag.Bool("no-browser", false, "Print the loopback URL without launching a browser")
	port := flag.Int("port", 8080, "Port for the web UI")
	flag.Parse()

	if *jsonOutput {
		*cli = true
	}

	if !*cli {
		fmt.Println()
		fmt.Println("🚀 Starting LLM Recommender...")
		fmt.Println("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
	}

	if !*cli && !*verbose {
		fmt.Print("🔍 Detecting hardware... ")
	}
	hw, err := hardware.Detect()
	if err != nil {
		fmt.Fprintf(os.Stderr, "\n❌ Error detecting hardware: %v\n", err)
		os.Exit(1)
	}
	if !*cli && !*verbose {
		fmt.Println("✓")
	}

	db := models.NewDatabase()
	if *cacheDir != "" {
		db = models.NewDatabaseWithCacheDir(*cacheDir)
	}

	// Always try to load cached data first
	if !*cli && !*verbose {
		fmt.Print("📂 Loading model database... ")
	}
	if err := db.Load(); err != nil {
		if !*cli {
			fmt.Println("(creating new)")
		}
	} else {
		if !*cli && !*verbose {
			fmt.Printf("✓ (%d models)\n", len(db.Models))
		}
	}

	// Refresh policy: live refresh on normal runs, visible stale warning on skipped runs.
	if !*skipUpdate {
		if !*cli {
			fmt.Println("🌐 Updating model database from online sources...")
			if !*verbose {
				fmt.Println("   This may take a few seconds on first run.")
			}
		}
		if err := db.Update(*verbose || !*cli); err != nil {
			fmt.Fprintf(os.Stderr, "\n⚠️  Warning: Could not fully update models: %v\n", err)
			fmt.Fprintf(os.Stderr, "   Continuing with cached data...\n")
		}
	} else if db.LastUpdated.IsZero() {
		fmt.Fprintln(os.Stderr, "Using bundled model metadata; live freshness is unknown.")
	} else if db.IsStale() {
		fmt.Fprintf(os.Stderr, "\n⚠️  Cached model DB is stale (%s old). Run without --skip-update to refresh from live sources.\n", humanAge(db.Age()))
	}

	if !*cli && !*verbose {
		fmt.Print("🤔 Analyzing hardware fit... ")
	}
	engine := recommender.New(hw, db, recommender.Goal(*goal))
	results := engine.Recommend()
	if !*cli && !*verbose {
		fmt.Println("✓")
	}

	if *cli {
		if *jsonOutput {
			fmt.Print(output.RenderJSON(hw, results))
		} else {
			fmt.Print(output.RenderTable(hw, results, len(db.Models), db.LastUpdated))
		}
		return
	}

	if !*cli {
		fmt.Println("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
	}

	curatedCount, dynamicCount := db.SourceCounts()
	if err := web.Serve(hw, results, len(db.Models), db.LastUpdated, curatedCount, dynamicCount, refreshStatus(db), *port, !*noBrowser); err != nil {
		fmt.Fprintf(os.Stderr, "❌ Error: %v\n", err)
		os.Exit(1)
	}
}

func refreshStatus(db *models.Database) string {
	if db.RefreshError != "" {
		return "refresh incomplete: " + db.RefreshError
	}
	if db.LastUpdated.IsZero() {
		return "bundled catalog; no live refresh"
	}
	if db.IsHardStale() {
		return fmt.Sprintf("cache stale, %s old", humanAge(db.Age()))
	}
	if db.IsStale() {
		return fmt.Sprintf("cache aging, %s old", humanAge(db.Age()))
	}
	if !db.LastSuccess.IsZero() {
		return fmt.Sprintf("catalog refresh ok, %s ago", humanAge(time.Since(db.LastSuccess)))
	}
	return "cache loaded"
}

func humanAge(d time.Duration) string {
	if d < time.Minute {
		return "just now"
	}
	if d < time.Hour {
		return fmt.Sprintf("%dm", int(d.Minutes()))
	}
	if d < 48*time.Hour {
		return fmt.Sprintf("%dh", int(d.Hours()))
	}
	return fmt.Sprintf("%dd", int(d.Hours()/24))
}

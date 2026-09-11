package models

import (
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestBundledCatalogHasNoLiveTimestamp(t *testing.T) {
	db := NewDatabaseWithCacheDir(t.TempDir())
	if err := db.Load(); err != nil {
		t.Fatal(err)
	}
	if len(db.Models) == 0 || !db.LastSuccess.IsZero() || !db.LastUpdated.IsZero() {
		t.Fatal("bundled data must not claim live freshness")
	}
}

func TestRefreshPreservesFailureAndPartialState(t *testing.T) {
	for _, tc := range []struct {
		name     string
		models   []Model
		err      error
		complete bool
	}{
		{name: "failure", err: errors.New("synthetic offline failure")},
		{name: "empty"},
		{name: "partial", models: []Model{{ID: "hf:example/model-7b", Name: "Example-7B"}}, err: errors.New("partial query failure")},
		{name: "complete", models: []Model{{ID: "hf:example/model-7b", Name: "Example-7B"}}, complete: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			db := NewDatabaseWithCacheDir(t.TempDir())
			if err := db.Load(); err != nil {
				t.Fatal(err)
			}
			previous := time.Now().Add(-48 * time.Hour).Round(0)
			db.LastUpdated = previous
			db.LastSuccess = previous
			enriched := false
			err := db.updateFrom(func() ([]Model, error) { return tc.models, tc.err }, func([]Model) { enriched = true }, false)
			if (err == nil) != tc.complete {
				t.Fatalf("unexpected refresh result: %v", err)
			}
			if tc.complete {
				if !db.LastSuccess.After(previous) || db.RefreshError != "" {
					t.Fatal("complete refresh not recorded")
				}
			} else if !db.LastSuccess.Equal(previous) || !db.LastUpdated.Equal(previous) || db.RefreshError == "" {
				t.Fatal("failed refresh changed success timestamp")
			}
			if enriched != (len(tc.models) > 0) {
				t.Fatal("unexpected enrichment")
			}
			restored := NewDatabaseWithCacheDir(db.cacheDir)
			if err := restored.Load(); err != nil {
				t.Fatal(err)
			}
			if restored.RefreshError != db.RefreshError || !restored.LastSuccess.Equal(db.LastSuccess) {
				t.Fatal("refresh status not persisted")
			}
		})
	}
}

func TestCatalogQueryFailuresAreReported(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/good":
			w.Write([]byte(`[{"id":"example/model-7B","tags":["text-generation"]}]`))
		case "/bad-json":
			w.Write([]byte(`invalid`))
		default:
			w.WriteHeader(http.StatusTooManyRequests)
		}
	}))
	defer server.Close()
	for _, path := range []string{"/bad-json", "/rate-limited"} {
		models, err := fetchHFQueries(server.Client(), []string{server.URL + "/good", server.URL + path})
		if len(models) != 1 || err == nil {
			t.Fatalf("partial refresh not reported: %v %v", models, err)
		}
	}
	models, err := fetchHFQueries(server.Client(), []string{server.URL + "/good"})
	if len(models) != 1 || err != nil {
		t.Fatalf("successful refresh failed: %v", err)
	}
}

func TestParameterNameEstimates(t *testing.T) {
	for name, want := range map[string]float64{"example/model-1.7B": 1.7, "example/model-72B": 72, "example/model-137m": .137, "example/Mixtral-8x7B-Instruct": 47, "example/Mixtral-8x22B": 141, "example/model-7B-v2": 7, "example/unlabelled": 0} {
		if got := guessParamsFromName(name); got != want {
			t.Errorf("%s: got %v want %v", name, got, want)
		}
	}
}

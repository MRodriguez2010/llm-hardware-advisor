# Public release verification

Verified on September 11, 2026 from a fresh Git checkout on Linux.
Runtime files, dependencies, caches, and generated reports are excluded from Git.
The repository includes an executable GitHub Actions workflow; local verification
below is distinct from the status of any hosted workflow run.

- Go 1.27.1; standard library only, no third-party Go modules.
- `go test -race ./...` and `go vet ./...` passed.
- Linux amd64/arm64, macOS amd64/arm64, and Windows amd64 builds passed.
  Cross-compilation does not validate those machines' GPU detection.
- Native Linux JSON output and offline browser mode worked from a fresh cache.
- Browser review checked 390px and 1440px widths, 22 result cards, no horizontal
  page overflow, and the protected Exit form shutting down the listener.
- One live metadata refresh completed with 226 catalog entries and no refresh
  error. Catalog size is a dated observation, not a fixed acceptance threshold.
- `govulncheck` 1.8.0 reported no known reachable vulnerabilities with Go 1.27.1.
- Ranking and throughput estimates are heuristics; no inference benchmark ran.

The public Git history was scanned with Gitleaks 8.30.1 with no findings. The
publication review also checked tracked files for private host paths, credentials,
operational data, and broken local documentation links. These checks do not
constitute an exhaustive security assessment. Reproduce the commands in README.md
and report any failure with the source revision and a synthetic example.

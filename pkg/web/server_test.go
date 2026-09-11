package web

import (
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/MRodriguez2010/llm-hardware-advisor/pkg/hardware"
)

func TestLocalRequestBoundary(t *testing.T) {
	const host = "127.0.0.1:8080"
	const token = "synthetic-test-token"
	for _, tc := range []struct {
		name, method, path, host, origin, site, body string
		status                                       int
		stopped                                      bool
	}{
		{name: "page", method: "GET", path: "/", host: host, status: 200},
		{name: "head", method: "HEAD", path: "/", host: host, status: 200},
		{name: "unknown", method: "GET", path: "/missing", host: host, status: 404},
		{name: "dns rebinding", method: "GET", path: "/", host: "attacker.example:8080", status: 403},
		{name: "cross origin", method: "GET", path: "/", host: host, origin: "https://attacker.example", status: 403},
		{name: "cross site", method: "GET", path: "/", host: host, site: "cross-site", status: 403},
		{name: "no GET mutation", method: "GET", path: "/exit", host: host, status: 405},
		{name: "missing token", method: "POST", path: "/exit", host: host, status: 403},
		{name: "wrong token", method: "POST", path: "/exit", host: host, body: "token=wrong", status: 403},
		{name: "query token rejected", method: "POST", path: "/exit?token=" + token, host: host, status: 403},
		{name: "valid shutdown", method: "POST", path: "/exit", host: host, origin: "http://" + host, body: "token=" + token, status: 200, stopped: true},
		{name: "cross origin shutdown", method: "POST", path: "/exit", host: host, origin: "https://attacker.example", body: "token=" + token, status: 403},
		{name: "oversized body", method: "POST", path: "/exit", host: host, body: "token=" + token + "&extra=" + strings.Repeat("x", 2048), status: 403},
	} {
		t.Run(tc.name, func(t *testing.T) {
			stopped := false
			handler, err := newHandler(PageData{ExitToken: token}, host, func() { stopped = true })
			if err != nil {
				t.Fatal(err)
			}
			request := httptest.NewRequest(tc.method, "http://"+host+tc.path, strings.NewReader(tc.body))
			request.Host = tc.host
			request.Header.Set("Content-Type", "application/x-www-form-urlencoded")
			request.Header.Set("Origin", tc.origin)
			request.Header.Set("Sec-Fetch-Site", tc.site)
			response := httptest.NewRecorder()
			handler.ServeHTTP(response, request)
			if response.Code != tc.status || stopped != tc.stopped {
				t.Fatalf("status=%d stopped=%v body=%s", response.Code, stopped, response.Body.String())
			}
			if response.Header().Get("Content-Security-Policy") == "" {
				t.Fatal("missing CSP")
			}
		})
	}
}

func TestTemplateEscapesMetadata(t *testing.T) {
	attack := `<script>alert("metadata")</script>`
	handler, err := newHandler(PageData{Hardware: HardwareData{CPU: attack}, ExitToken: "synthetic"}, "127.0.0.1:8080", func() {})
	if err != nil {
		t.Fatal(err)
	}
	response := httptest.NewRecorder()
	handler.ServeHTTP(response, httptest.NewRequest("GET", "http://127.0.0.1:8080/", nil))
	if strings.Contains(response.Body.String(), attack) || !strings.Contains(response.Body.String(), "&lt;script&gt;") {
		t.Fatal("metadata was not escaped")
	}
}

func TestServeReturnsBindError(t *testing.T) {
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	_, portString, _ := net.SplitHostPort(listener.Addr().String())
	port, _ := strconv.Atoi(portString)
	done := make(chan error, 1)
	go func() { done <- Serve(&hardware.Info{}, nil, 0, time.Time{}, 0, 0, "test", port, false) }()
	select {
	case err := <-done:
		if err == nil {
			t.Fatal("expected occupied port error")
		}
	case <-time.After(time.Second):
		t.Fatal("Serve hung after bind failure")
	}
}

func TestShutdownFormHasToken(t *testing.T) {
	token := "synthetic-token"
	handler, _ := newHandler(PageData{ExitToken: token}, "127.0.0.1:8080", func() {})
	response := httptest.NewRecorder()
	handler.ServeHTTP(response, httptest.NewRequest(http.MethodGet, "http://127.0.0.1:8080/", nil))
	if !strings.Contains(response.Body.String(), `method="post" action="/exit"`) || !strings.Contains(response.Body.String(), url.QueryEscape(token)) {
		t.Fatal("shutdown form missing")
	}
}

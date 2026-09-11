BINARY_NAME=llm-hardware-advisor
BUILD_DIR=dist
GO?=go

.PHONY: build build-all clean run test

build:
	"$(GO)" build -buildvcs=false -o $(BINARY_NAME) ./cmd/llm-hardware-advisor

run: build
	./$(BINARY_NAME)

build-all: clean
	mkdir -p $(BUILD_DIR)
	CGO_ENABLED=0 GOOS=linux   GOARCH=amd64 "$(GO)" build -buildvcs=false -o $(BUILD_DIR)/$(BINARY_NAME)-linux-amd64   ./cmd/llm-hardware-advisor
	CGO_ENABLED=0 GOOS=linux   GOARCH=arm64 "$(GO)" build -buildvcs=false -o $(BUILD_DIR)/$(BINARY_NAME)-linux-arm64   ./cmd/llm-hardware-advisor
	CGO_ENABLED=0 GOOS=darwin  GOARCH=amd64 "$(GO)" build -buildvcs=false -o $(BUILD_DIR)/$(BINARY_NAME)-darwin-amd64  ./cmd/llm-hardware-advisor
	CGO_ENABLED=0 GOOS=darwin  GOARCH=arm64 "$(GO)" build -buildvcs=false -o $(BUILD_DIR)/$(BINARY_NAME)-darwin-arm64  ./cmd/llm-hardware-advisor
	CGO_ENABLED=0 GOOS=windows GOARCH=amd64 "$(GO)" build -buildvcs=false -o $(BUILD_DIR)/$(BINARY_NAME)-windows-amd64.exe ./cmd/llm-hardware-advisor

clean:
	rm -rf $(BUILD_DIR) $(BINARY_NAME)

test:
	"$(GO)" test -buildvcs=false -v ./...

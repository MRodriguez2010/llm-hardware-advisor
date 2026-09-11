package hardware

import (
	"bufio"
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"regexp"
	"runtime"
	"strconv"
	"strings"
)

type Info struct {
	OS     string
	Arch   string
	CPU    CPUInfo
	Memory MemoryInfo
	GPUs   []GPUDevice
}

type CPUInfo struct {
	Model   string
	Cores   int
	Threads int
	SpeedHz float64
}

type MemoryInfo struct {
	TotalBytes uint64
}

type GPUDevice struct {
	Name      string
	VRAMBytes uint64
	Vendor    string
}

func Detect() (*Info, error) {
	info := &Info{
		OS:   runtime.GOOS,
		Arch: runtime.GOARCH,
	}

	if err := detectCPU(info); err != nil {
		return nil, fmt.Errorf("cpu detection: %w", err)
	}
	if err := detectMemory(info); err != nil {
		return nil, fmt.Errorf("memory detection: %w", err)
	}
	detectGPU(info)

	return info, nil
}

func (i *Info) TotalVRAMBytes() uint64 {
	var total uint64
	for _, g := range i.GPUs {
		total += g.VRAMBytes
	}
	return total
}

func (i *Info) HasGPU() bool {
	return len(i.GPUs) > 0
}

func (i *Info) RAMForInference() uint64 {
	return uint64(float64(i.Memory.TotalBytes) * 0.75)
}

func bytesToGB(b uint64) float64 {
	return float64(b) / (1024 * 1024 * 1024)
}

func (i *Info) Summary() string {
	var sb strings.Builder
	sb.WriteString(fmt.Sprintf("  OS/Arch : %s/%s\n", i.OS, i.Arch))
	sb.WriteString(fmt.Sprintf("  CPU     : %s (%d cores / %d threads)", i.CPU.Model, i.CPU.Cores, i.CPU.Threads))
	if i.CPU.SpeedHz > 0 {
		sb.WriteString(fmt.Sprintf(" @ %.1f GHz", i.CPU.SpeedHz/1e9))
	}
	sb.WriteString("\n")
	sb.WriteString(fmt.Sprintf("  RAM     : %.1f GB\n", bytesToGB(i.Memory.TotalBytes)))
	if len(i.GPUs) == 0 {
		sb.WriteString("  GPU     : None detected (CPU-only inference)\n")
	} else {
		for idx, g := range i.GPUs {
			sb.WriteString(fmt.Sprintf("  GPU #%d  : %s (%.1f GB VRAM) [%s]\n", idx, g.Name, bytesToGB(g.VRAMBytes), g.Vendor))
		}
	}
	return sb.String()
}

func detectCPU(info *Info) error {
	switch runtime.GOOS {
	case "linux":
		return detectCPULinux(info)
	case "darwin":
		return detectCPUDarwin(info)
	case "windows":
		return detectCPUWindows(info)
	default:
		info.CPU = CPUInfo{Model: "Unknown", Cores: runtime.NumCPU(), Threads: runtime.NumCPU()}
		return nil
	}
}

func detectCPULinux(info *Info) error {
	data, err := os.ReadFile("/proc/cpuinfo")
	if err != nil {
		info.CPU = CPUInfo{Model: "Unknown", Cores: runtime.NumCPU(), Threads: runtime.NumCPU()}
		return nil
	}

	var modelName string
	physicalIDs := map[string]bool{}
	var threads int

	scanner := bufio.NewScanner(bytes.NewReader(data))
	for scanner.Scan() {
		line := scanner.Text()
		parts := strings.SplitN(line, ":", 2)
		if len(parts) != 2 {
			continue
		}
		key := strings.TrimSpace(parts[0])
		val := strings.TrimSpace(parts[1])

		switch key {
		case "model name":
			if modelName == "" {
				modelName = val
			}
			threads++
		case "physical id":
			physicalIDs[val] = true
		case "cpu MHz":
			if info.CPU.SpeedHz == 0 {
				if mhz, err := strconv.ParseFloat(val, 64); err == nil {
					info.CPU.SpeedHz = mhz * 1e6
				}
			}
		}
	}

	cores := runtime.NumCPU()
	coreFile, err := os.ReadFile("/sys/devices/system/cpu/cpu0/topology/core_siblings_list")
	if err == nil {
		siblings := strings.TrimSpace(string(coreFile))
		if strings.Contains(siblings, "-") || strings.Contains(siblings, ",") {
			cores = threads / 2
			if cores < 1 {
				cores = 1
			}
		}
	}

	if modelName == "" {
		modelName = "Unknown"
	}
	info.CPU = CPUInfo{
		Model:   modelName,
		Cores:   cores,
		Threads: threads,
		SpeedHz: info.CPU.SpeedHz,
	}
	return nil
}

func detectCPUDarwin(info *Info) error {
	model := runCmd("sysctl", "-n", "machdep.cpu.brand_string")
	coreCount := runCmd("sysctl", "-n", "hw.physicalcpu")
	threadCount := runCmd("sysctl", "-n", "hw.logicalcpu")
	freqStr := runCmd("sysctl", "-n", "hw.cpufrequency")

	cores, _ := strconv.Atoi(strings.TrimSpace(coreCount))
	threads, _ := strconv.Atoi(strings.TrimSpace(threadCount))
	freq, _ := strconv.ParseFloat(strings.TrimSpace(freqStr), 64)

	if cores == 0 {
		cores = runtime.NumCPU()
	}
	if threads == 0 {
		threads = runtime.NumCPU()
	}

	info.CPU = CPUInfo{
		Model:   strings.TrimSpace(model),
		Cores:   cores,
		Threads: threads,
		SpeedHz: freq,
	}
	return nil
}

func detectCPUWindows(info *Info) error {
	model := runCmd("wmic", "cpu", "get", "Name", "/value")
	model = strings.TrimPrefix(model, "Name=")
	model = strings.TrimSpace(model)

	coresStr := runCmd("wmic", "cpu", "get", "NumberOfCores", "/value")
	coresStr = strings.TrimPrefix(coresStr, "NumberOfCores=")
	cores, _ := strconv.Atoi(strings.TrimSpace(coresStr))

	threadsStr := runCmd("wmic", "cpu", "get", "NumberOfLogicalProcessors", "/value")
	threadsStr = strings.TrimPrefix(threadsStr, "NumberOfLogicalProcessors=")
	threads, _ := strconv.Atoi(strings.TrimSpace(threadsStr))

	speedStr := runCmd("wmic", "cpu", "get", "MaxClockSpeed", "/value")
	speedStr = strings.TrimPrefix(speedStr, "MaxClockSpeed=")
	speedMhz, _ := strconv.ParseFloat(strings.TrimSpace(speedStr), 64)

	if cores == 0 {
		cores = runtime.NumCPU()
	}
	if threads == 0 {
		threads = runtime.NumCPU()
	}
	if model == "" {
		model = "Unknown"
	}

	info.CPU = CPUInfo{
		Model:   model,
		Cores:   cores,
		Threads: threads,
		SpeedHz: speedMhz * 1e6,
	}
	return nil
}

func detectMemory(info *Info) error {
	switch runtime.GOOS {
	case "linux":
		return detectMemoryLinux(info)
	case "darwin":
		return detectMemoryDarwin(info)
	case "windows":
		return detectMemoryWindows(info)
	default:
		return fmt.Errorf("unsupported OS: %s", runtime.GOOS)
	}
}

func detectMemoryLinux(info *Info) error {
	data, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return err
	}
	scanner := bufio.NewScanner(bytes.NewReader(data))
	for scanner.Scan() {
		line := scanner.Text()
		if strings.HasPrefix(line, "MemTotal:") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				kb, _ := strconv.ParseUint(fields[1], 10, 64)
				info.Memory.TotalBytes = kb * 1024
				return nil
			}
		}
	}
	return fmt.Errorf("could not parse /proc/meminfo")
}

func detectMemoryDarwin(info *Info) error {
	out := runCmd("sysctl", "-n", "hw.memsize")
	b, err := strconv.ParseUint(strings.TrimSpace(out), 10, 64)
	if err != nil {
		return err
	}
	info.Memory.TotalBytes = b
	return nil
}

func detectMemoryWindows(info *Info) error {
	out := runCmd("wmic", "ComputerSystem", "get", "TotalPhysicalMemory", "/value")
	out = strings.TrimPrefix(out, "TotalPhysicalMemory=")
	b, err := strconv.ParseUint(strings.TrimSpace(out), 10, 64)
	if err != nil {
		return err
	}
	info.Memory.TotalBytes = b
	return nil
}

func detectGPU(info *Info) {
	switch runtime.GOOS {
	case "linux":
		detectGPULinux(info)
		if len(info.GPUs) == 0 {
			detectGPULspci(info)
		}
	case "darwin":
		detectGPUDarwin(info)
	case "windows":
		detectGPUWindows(info)
	}
}

func detectGPULinux(info *Info) {
	out := runCmd("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits")
	if out == "" {
		return
	}
	for _, line := range strings.Split(strings.TrimSpace(out), "\n") {
		parts := strings.SplitN(line, ",", 2)
		if len(parts) != 2 {
			continue
		}
		name := strings.TrimSpace(parts[0])
		vramMB, _ := strconv.ParseUint(strings.TrimSpace(parts[1]), 10, 64)
		info.GPUs = append(info.GPUs, GPUDevice{
			Name:      name,
			VRAMBytes: vramMB * 1024 * 1024,
			Vendor:    "nvidia",
		})
	}
}

func detectGPULspci(info *Info) {
	out := runCmd("lspci")
	if out == "" {
		return
	}
	reVGA := regexp.MustCompile(`(?i)(VGA|3D|Display).*:\s*(.+)`)
	for _, line := range strings.Split(out, "\n") {
		m := reVGA.FindStringSubmatch(line)
		if len(m) >= 3 {
			name := strings.TrimSpace(m[2])
			vendor := "unknown"
			nameLower := strings.ToLower(name)
			switch {
			case strings.Contains(nameLower, "nvidia"):
				vendor = "nvidia"
			case strings.Contains(nameLower, "amd") || strings.Contains(nameLower, "radeon"):
				vendor = "amd"
			case strings.Contains(nameLower, "intel"):
				vendor = "intel"
			}
			info.GPUs = append(info.GPUs, GPUDevice{
				Name:   name,
				Vendor: vendor,
			})
		}
	}
}

func detectGPUDarwin(info *Info) {
	out := runCmd("system_profiler", "SPDisplaysDataType")
	if out == "" {
		return
	}

	var currentName string
	for _, line := range strings.Split(out, "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "Chipset Model:") {
			currentName = strings.TrimPrefix(trimmed, "Chipset Model:")
			currentName = strings.TrimSpace(currentName)
		}
		if strings.HasPrefix(trimmed, "VRAM") && currentName != "" {
			re := regexp.MustCompile(`(\d+)\s*(MB|GB)`)
			m := re.FindStringSubmatch(trimmed)
			if len(m) >= 3 {
				val, _ := strconv.ParseUint(m[1], 10, 64)
				if strings.ToUpper(m[2]) == "GB" {
					val *= 1024
				}
				vendor := "apple"
				if strings.Contains(strings.ToLower(currentName), "nvidia") {
					vendor = "nvidia"
				} else if strings.Contains(strings.ToLower(currentName), "amd") {
					vendor = "amd"
				}
				info.GPUs = append(info.GPUs, GPUDevice{
					Name:      currentName,
					VRAMBytes: val * 1024 * 1024,
					Vendor:    vendor,
				})
				currentName = ""
			}
		}
	}

	if len(info.GPUs) == 0 && strings.Contains(strings.ToLower(out), "apple") {
		ramBytes := uint64(0)
		memOut := runCmd("sysctl", "-n", "hw.memsize")
		if b, err := strconv.ParseUint(strings.TrimSpace(memOut), 10, 64); err == nil {
			ramBytes = b
		}
		chipName := runCmd("sysctl", "-n", "machdep.cpu.brand_string")
		chipName = strings.TrimSpace(chipName)
		if chipName == "" {
			chipName = "Apple Silicon"
		}
		sharedVRAM := uint64(float64(ramBytes) * 0.75)
		info.GPUs = append(info.GPUs, GPUDevice{
			Name:      chipName + " (Unified Memory)",
			VRAMBytes: sharedVRAM,
			Vendor:    "apple",
		})
	}
}

func detectGPUWindows(info *Info) {
	out := runCmd("wmic", "path", "win32_VideoController", "get", "Name,AdapterRAM", "/value")
	blocks := strings.Split(out, "\r\n\r\n")
	for _, block := range blocks {
		var name string
		var vram uint64
		for _, line := range strings.Split(block, "\n") {
			line = strings.TrimSpace(line)
			if strings.HasPrefix(line, "Name=") {
				name = strings.TrimPrefix(line, "Name=")
			}
			if strings.HasPrefix(line, "AdapterRAM=") {
				v := strings.TrimPrefix(line, "AdapterRAM=")
				vram, _ = strconv.ParseUint(strings.TrimSpace(v), 10, 64)
			}
		}
		if name != "" {
			vendor := "unknown"
			nameLower := strings.ToLower(name)
			switch {
			case strings.Contains(nameLower, "nvidia"):
				vendor = "nvidia"
			case strings.Contains(nameLower, "amd") || strings.Contains(nameLower, "radeon"):
				vendor = "amd"
			case strings.Contains(nameLower, "intel"):
				vendor = "intel"
			}
			info.GPUs = append(info.GPUs, GPUDevice{
				Name:      name,
				VRAMBytes: vram,
				Vendor:    vendor,
			})
		}
	}
}

func runCmd(name string, args ...string) string {
	cmd := exec.Command(name, args...)
	out, err := cmd.Output()
	if err != nil {
		return ""
	}
	return string(out)
}

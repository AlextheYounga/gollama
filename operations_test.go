package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/sammcj/gollama/v2/config"
)

func TestRunModel(t *testing.T) {
	// Determine if we're running in CI
	inCI := os.Getenv("CI") != "" || os.Getenv("GITHUB_ACTIONS") != ""

	// if we're running in CI, simply skip these tests
	if inCI {
		t.Skip("Skipping operations tests in CI")
	} else {

		tests := []struct {
			name         string
			model        string
			cfg          *config.Config
			expectDocker bool
			expectError  bool
		}{
			{
				name:         "Run with Docker",
				model:        "test-model",
				cfg:          &config.Config{DockerContainer: "test-container"},
				expectDocker: true,
				expectError:  inCI, // Expect error in CI since docker won't be available
			},
			{
				name:         "Run without Docker",
				model:        "test-model",
				cfg:          &config.Config{DockerContainer: ""},
				expectDocker: false,
				expectError:  inCI, // Expect error in CI since ollama won't be available
			},
			{
				name:         "Run with Docker set to false",
				model:        "test-model",
				cfg:          &config.Config{DockerContainer: "false"},
				expectDocker: false,
				expectError:  inCI, // Expect error in CI since ollama won't be available
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				cmd := runModel(tt.model, tt.cfg)
				if (cmd == nil) != tt.expectError {
					t.Errorf("runModel() error = %v, expectError %v", cmd == nil, tt.expectError)
					t.Logf("cmd: %v", cmd)
					return
				}
				// Further assertions can be added based on how you want to validate the `tea.Cmd` returned
			})
		}
	}
}

func TestGetAvailableModels(t *testing.T) {
	// Create a temporary directory structure for testing
	tempDir := t.TempDir()

	// Create manifest directory structure
	manifestDir := filepath.Join(tempDir, "manifests", "registry.ollama.ai", "library", "testmodel", "v1")
	err := os.MkdirAll(manifestDir, 0755)
	if err != nil {
		t.Fatalf("Failed to create manifest directory: %v", err)
	}

	// Create a manifest file
	manifestContent := `{
		"schemaVersion": 2,
		"mediaType": "application/vnd.docker.distribution.manifest.v2+json",
		"config": {
			"mediaType": "application/vnd.docker.container.image.v1+json",
			"digest": "sha256:abcd1234",
			"size": 100
		},
		"layers": [
			{
				"mediaType": "application/vnd.ollama.image.model",
				"digest": "sha256:blob1",
				"size": 1000
			}
		]
	}`
	manifestPath := filepath.Join(manifestDir, "latest")
	err = os.WriteFile(manifestPath, []byte(manifestContent), 0644)
	if err != nil {
		t.Fatalf("Failed to create manifest file: %v", err)
	}

	// Test getAvailableModels
	models, err := getAvailableModels(tempDir)
	if err != nil {
		t.Fatalf("getAvailableModels failed: %v", err)
	}

	expected := []string{"testmodel:latest"}
	if len(models) != len(expected) {
		t.Errorf("Expected %d models, got %d", len(expected), len(models))
	}

	if len(models) > 0 && models[0] != expected[0] {
		t.Errorf("Expected model %s, got %s", expected[0], models[0])
	}
}

func TestParseManifestBlobs(t *testing.T) {
	// Create a temporary manifest file
	tempDir := t.TempDir()
	manifestPath := filepath.Join(tempDir, "manifest.json")

	manifestContent := `{
		"schemaVersion": 2,
		"mediaType": "application/vnd.docker.distribution.manifest.v2+json",
		"config": {
			"mediaType": "application/vnd.docker.container.image.v1+json",
			"digest": "sha256:abcd1234",
			"size": 100
		},
		"layers": [
			{
				"mediaType": "application/vnd.ollama.image.model",
				"digest": "sha256:blob1",
				"size": 1000
			},
			{
				"mediaType": "application/vnd.ollama.image.template",
				"digest": "sha256:blob2",
				"size": 500
			}
		]
	}`

	err := os.WriteFile(manifestPath, []byte(manifestContent), 0644)
	if err != nil {
		t.Fatalf("Failed to create manifest file: %v", err)
	}

	// Test parseManifestBlobs
	blobs, err := parseManifestBlobs(manifestPath)
	if err != nil {
		t.Fatalf("parseManifestBlobs failed: %v", err)
	}

	expected := []string{"sha256-abcd1234", "sha256-blob1", "sha256-blob2"}
	if len(blobs) != len(expected) {
		t.Errorf("Expected %d blobs, got %d", len(expected), len(blobs))
	}

	for i, expectedBlob := range expected {
		if i >= len(blobs) || blobs[i] != expectedBlob {
			t.Errorf("Expected blob %s at index %d, got %s", expectedBlob, i, blobs[i])
		}
	}
}

func TestCopyFile(t *testing.T) {
	// Create temporary files
	tempDir := t.TempDir()
	srcFile := filepath.Join(tempDir, "source.txt")
	destFile := filepath.Join(tempDir, "dest.txt")

	content := "test content"
	err := os.WriteFile(srcFile, []byte(content), 0644)
	if err != nil {
		t.Fatalf("Failed to create source file: %v", err)
	}

	// Test copyFile
	err = copyFile(srcFile, destFile)
	if err != nil {
		t.Fatalf("copyFile failed: %v", err)
	}

	// Verify content
	destContent, err := os.ReadFile(destFile)
	if err != nil {
		t.Fatalf("Failed to read dest file: %v", err)
	}

	if string(destContent) != content {
		t.Errorf("Expected content %s, got %s", content, string(destContent))
	}
}

func TestGetAvailableModelsFromDir(t *testing.T) {
	// Create a temporary directory structure for testing
	tempDir := t.TempDir()

	// Create manifest directory structure
	manifestDir := filepath.Join(tempDir, "manifests", "registry.ollama.ai", "library", "testmodel", "v1")
	err := os.MkdirAll(manifestDir, 0755)
	if err != nil {
		t.Fatalf("Failed to create manifest directory: %v", err)
	}

	// Create a manifest file
	manifestContent := `{
		"schemaVersion": 2,
		"mediaType": "application/vnd.docker.distribution.manifest.v2+json",
		"config": {
			"mediaType": "application/vnd.docker.container.image.v1+json",
			"digest": "sha256:abcd1234",
			"size": 100
		},
		"layers": [
			{
				"mediaType": "application/vnd.ollama.image.model",
				"digest": "sha256:blob1",
				"size": 1000
			}
		]
	}`
	manifestPath := filepath.Join(manifestDir, "latest")
	err = os.WriteFile(manifestPath, []byte(manifestContent), 0644)
	if err != nil {
		t.Fatalf("Failed to create manifest file: %v", err)
	}

	// Test getAvailableModelsFromDir
	models, err := getAvailableModelsFromDir(tempDir)
	if err != nil {
		t.Fatalf("getAvailableModelsFromDir failed: %v", err)
	}

	if len(models) != 1 {
		t.Errorf("Expected 1 model, got %d", len(models))
	}

	if len(models) > 0 {
		if models[0].Name != "testmodel:latest" {
			t.Errorf("Expected model name 'testmodel:latest', got %s", models[0].Name)
		}
		if models[0].ID != "abcd1234" {
			t.Errorf("Expected model ID 'abcd1234', got %s", models[0].ID)
		}
	}
}

# DGX Hermes Agent Runtime

This repository contains the runnable MVP runtime used by the Learning Path **Build a Persistent Local AI Agent on DGX Spark**.

The project demonstrates a local AI runtime where an Arm CPU coordinates long-running orchestration workflows while a GPU accelerates local inference, embedding generation, and workspace cognition.

## Architecture

```text
workspace/inbox document
    -> Hermes Agent
    -> Ollama inference and embeddings
    -> Qdrant vector memory
    -> semantic retrieval and workspace cognition
```

The runtime uses:

| Component | Role |
|---|---|
| Hermes Agent | CPU-side orchestration runtime |
| Ollama | Local inference and embedding backend |
| Qdrant | Persistent vector memory |
| Open WebUI | Browser-based local model interface |

Ollama and Qdrant are implementation choices for this MVP. The same orchestration pattern can be adapted to other inference backends and vector databases.

## Requirements

- NVIDIA DGX Spark or another Arm platform with GPU-enabled containers
- Docker Engine
- Docker Compose plugin
- NVIDIA Container Toolkit
- At least 15 GB of available disk space

## Repository Layout

```text
.
|-- compose/
|   `-- docker-compose.yml
|-- hermes/
|   |-- Dockerfile
|   `-- agent.py
|-- samples/
|   |-- cpu-orchestration-note.txt
|   |-- gpu-inference-note.txt
|   `-- semantic-memory-note.txt
`-- workspace/
    |-- config/
    |   `-- runtime.json
    |-- inbox/
    |   `-- .gitkeep
    |-- logs/
    |   `-- .gitkeep
    |-- memory/
    |   `-- .gitkeep
    `-- processed/
        `-- .gitkeep
```

Docker creates the `models/` and `qdrant/` directories when the runtime starts.

## Start the Runtime

From the repository root:

```bash
docker compose -f compose/docker-compose.yml up -d
```

Verify the services:

```bash
docker ps
```

You should see:

```text
ollama
qdrant
open-webui
hermes
```

## Pull Models

Pull the local language model:

```bash
docker exec -it ollama ollama pull qwen2.5:7b
```

Pull the embedding model:

```bash
docker exec -it ollama ollama pull nomic-embed-text
```

## Watch Hermes Logs

```bash
docker logs -f hermes
```

Hermes watches:

```text
/workspace/inbox
```

## Ingest a Document

Copy a sample file into the inbox:

```bash
cp samples/cpu-orchestration-note.txt workspace/inbox/cpu-orchestration-note-$(date +%s).txt
```

Hermes should summarize the file, generate an embedding, and store vector memory in Qdrant.

## Query Workspace Memory

Create a query file:

```bash
echo "How do CPUs help persistent AI systems?" > workspace/query.txt
```

Hermes reads `workspace/query.txt`, performs semantic retrieval, removes the query file, and prints the response in the Hermes logs.

## Workspace Cognition

Hermes periodically writes a workspace summary to:

```text
workspace/memory/workspace-summary.txt
```

The schedule is controlled by:

```text
workspace/config/runtime.json
```

## MVP Scope

This repository intentionally mirrors the Learning Path MVP. It validates the end-to-end architecture, but it does not yet handle production concerns such as repeated updates to the same file, deduplication, re-indexing, versioned memory records, or file modification events.

Use new filenames during validation so the filesystem `on_created()` event is triggered.

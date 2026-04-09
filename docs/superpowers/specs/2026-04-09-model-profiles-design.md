# Model Profiles Design

**Date:** 2026-04-09
**Status:** Draft
**Author:** Sehyeon Park (with Claude)

## Problem

The current model serving setup uses a single `models.yaml` file with `enabled: true/false` toggles to switch between models. This causes three pain points when frequently swapping which models are served:

1. **Untracked changes** — `models.yaml` is edited and `generate.py && docker compose up -d` is run without committing, so intermediate states disappear.
2. **Hard to find prior setups** — Even when commits exist, locating "the config that worked well for Gemma last week" requires hunting through git diffs.
3. **Cumbersome rollback** — Restoring an old config means manually checking out a file from history.

The user wants to add `gemma4-31b-it`, `nemotron-nano`, and `EXAONE-4.5-33B` as additional serving options without losing the existing Qwen setup or polluting a single config file with disabled entries.

## Goals

- Make it trivial to switch between named, fully-defined model serving configurations.
- Preserve every past serving configuration as a first-class file (not a git diff).
- Keep the existing `generate.py` validation pipeline unchanged.
- Support models that need a custom vLLM image (e.g. EXAONE-4.5-33B).

## Non-Goals

- Automatic git commit/snapshot on config change. The user explicitly rejected this — file-level history via profile files is enough.
- Hot-swapping models without restarting docker compose.
- Cross-profile model definition reuse (DRY). Each profile is fully self-contained, even if that means duplicating model parameters.
- Runtime GPU placement override. GPU layout is baked into each profile; if a different layout is needed, create another profile.

## Design

### Directory structure

```
infra/
├── profiles/
│   ├── qwen-default.yaml         # Migrated from current models.yaml
│   ├── qwen-122b.yaml            # Migrated from disabled entry
│   ├── qwen-35b-claude.yaml      # Migrated from disabled entry
│   ├── gemma-nemotron.yaml       # NEW
│   ├── exaone-4.5-33b.yaml       # NEW
│   └── README.md                 # Profile authoring guide
├── docker/
│   └── vllm-exaone/
│       └── Dockerfile            # Custom vLLM image with EXAONE transformers fork
├── .active-profile               # Last-used profile name (gitignored)
├── generate.py                   # Updated CLI
├── docker-compose.yml            # Generated artifact (unchanged format)
└── models.yaml                   # Removed after migration verification
```

### Profile file format

Each profile is a complete config file with the **same schema as the existing `models.yaml`** — `global` section plus `models` section. There is no profile-specific frontmatter, no inheritance, no shared base. A profile is simply "what `models.yaml` would look like if I wanted exactly this set of models running."

A profile may set `global.vllm_image` to a non-default image, which is how EXAONE-4.5-33B uses its custom-built image.

### `generate.py` CLI changes

```bash
# Generate compose from a named profile
python generate.py --profile gemma-nemotron
# → reads profiles/gemma-nemotron.yaml
# → writes docker-compose.yml
# → writes "gemma-nemotron" to .active-profile

# No arg → use last active profile
python generate.py
# → reads .active-profile, falls back to error if missing

# List available profiles
python generate.py --list

# Show currently active profile
python generate.py --current
```

The existing `--config` and `--output` flags remain for backward compatibility but are deprioritized in `--help` output. `--profile` and `--config` are mutually exclusive.

### Active profile tracking

`.active-profile` is a single-line text file containing the profile name (e.g. `gemma-nemotron`). It is:

- Written by `generate.py --profile <name>` on success.
- Read by `generate.py` when no `--profile` is given.
- Listed in `.gitignore` — it represents local server state, not project state.
- Reported by `--current`.

If `.active-profile` references a profile that no longer exists, `generate.py` errors with the available profile list and tells the user to specify `--profile` explicitly.

### Validation

The existing `validate_config()` function in `generate.py` is reused as-is:

- GPU device conflicts within a profile
- Port conflicts within a profile
- Model directory existence checks
- VRAM budget warnings

New validation:

- `--profile <name>`: profile file must exist; otherwise error with list of available profiles.
- Profile name format: lowercase, hyphens only, no path separators (prevents `../` shenanigans).

### Migration plan

1. Create `profiles/qwen-default.yaml` as a copy of the current `models.yaml`, keeping only `qwen3.5-27b` and `qwen3.5-27b-claude` as `enabled: true`.
2. Create `profiles/qwen-122b.yaml` containing only the `qwen3.5-122b` entry as `enabled: true`.
3. Create `profiles/qwen-35b-claude.yaml` containing only the `qwen3.5-35b-claude` entry as `enabled: true`.
4. Create the new profiles: `gemma-nemotron.yaml`, `exaone-4.5-33b.yaml`.
5. Verify `python generate.py --profile qwen-default` produces a `docker-compose.yml` byte-identical to (or semantically equivalent to) the one currently checked in.
6. After verification, remove `models.yaml` in a separate commit so the migration is reversible.

### EXAONE-4.5-33B custom image

EXAONE-4.5-33B requires a transformers fork (`git+https://github.com/nuxlear/transformers.git@add-exaone4_5`) that is not in the standard `vllm/vllm-openai:latest` image. This is a known pattern for newly released models — we handle it with a thin custom Dockerfile.

**`docker/vllm-exaone/Dockerfile`:**

```dockerfile
FROM vllm/vllm-openai:latest

RUN pip install --no-deps --force-reinstall \
    git+https://github.com/nuxlear/transformers.git@add-exaone4_5

# Sanity check that transformers still imports
RUN python -c "import transformers; print(transformers.__version__)"
```

**Build instructions** (documented in `profiles/README.md`):

```bash
docker build -t vllm-exaone:latest docker/vllm-exaone/
```

The EXAONE profile then sets `global.vllm_image: vllm-exaone:latest`. If the upstream vLLM image gains EXAONE support later, the profile can be updated to use the standard image and the custom Dockerfile can be deleted.

### Profile contents

#### `profiles/gemma-nemotron.yaml`

Two models on the 4×A100 box:

- `gemma4-31b-it`: GPUs [0, 1], TP=2, BF16, port 8001
- `nemotron-nano`: GPU [2], TP=1, BF16, port 8002

Exact `model_id` and `model_path` values are filled in when the user provides them; placeholders flagged in the file with TODO comments.

#### `profiles/exaone-4.5-33b.yaml`

```yaml
global:
  model_base_path: /home/separk/workspace/pungkook/models
  vllm_image: vllm-exaone:latest
  gateway_port: 8000
  api_key: ""

models:
  exaone-4.5-33b:
    enabled: true
    model_id: LGAI-EXAONE/EXAONE-4.5-33B
    model_path: EXAONE-4.5-33B
    port: 8001
    gpus: [0, 1]
    tensor_parallel: 2
    dtype: bfloat16
    quantization: null
    max_model_len: 65536          # 262K supported but VRAM-limited on A100
    gpu_memory_utilization: 0.92
    max_num_seqs: 32
    max_num_batched_tokens: 65536
    swap_space: 8
    extra_args:
      - "--trust-remote-code"
      - "--reasoning-parser=qwen3"
      - "--enable-auto-tool-choice"
      - "--tool-call-parser=hermes"
      - '--limit-mm-per-prompt={"image":10}'
```

**Rationale for parameter choices:**

- `max_model_len: 65536` — HuggingFace lists 262K as the max, but 33B BF16 weights (~66 GB) on 2× A100-40GB leaves limited headroom for KV cache. 64K is a safe starting point; can be tuned upward after observing memory usage.
- `max_num_seqs: 32` — Lower than other profiles (default 64) because 33B is bigger.
- Reasoning/tool parser flags come from the HuggingFace model card recommendations.

## Components

| Component | Responsibility | Interface |
|-----------|---------------|-----------|
| `profiles/*.yaml` | Self-contained model serving configurations | YAML, `models.yaml` schema |
| `generate.py` | Resolve profile, validate, emit `docker-compose.yml` | CLI: `--profile`, `--list`, `--current` |
| `.active-profile` | Track which profile last produced the running compose | Single-line text file |
| `docker/vllm-exaone/Dockerfile` | Custom vLLM image with EXAONE transformers fork | Built locally as `vllm-exaone:latest` |
| `profiles/README.md` | Document profile format, how to add a new profile, custom image build steps | Markdown |

## Data Flow

```
User chooses profile
    │
    ▼
python generate.py --profile gemma-nemotron
    │
    ▼
load profiles/gemma-nemotron.yaml ──► validate_config()
    │                                       │
    │                              (GPU/port/path checks)
    │                                       │
    ▼                                       ▼
generate_compose() ──► write docker-compose.yml
    │
    ▼
write "gemma-nemotron" → .active-profile
    │
    ▼
User runs: docker compose up -d
```

## Error Handling

| Situation | Behavior |
|-----------|----------|
| `--profile foo` and `profiles/foo.yaml` doesn't exist | Print available profiles, exit non-zero |
| No `--profile` and no `.active-profile` | Print available profiles, tell user to pick one, exit non-zero |
| `.active-profile` references a deleted profile | Same as above |
| Profile name contains `/`, `..`, or uppercase | Reject with format-error message |
| Profile YAML is malformed | Existing YAML parser error surfaces unchanged |
| GPU/port/path validation fails | Existing `validate_config()` errors surface unchanged |
| `vllm-exaone:latest` image not built locally | Docker compose error surfaces; `profiles/README.md` documents the build step |

## Testing

New tests in `tests/test_generate.py`:

1. **Profile loading happy path** — `load_profile("qwen-default")` returns same dict as loading `models.yaml` did before.
2. **Profile not found** — `load_profile("nonexistent")` raises with available profiles list in message.
3. **Profile name validation** — `load_profile("../etc/passwd")` rejected.
4. **`--list` output** — Lists all `.yaml` files in `profiles/`, sorted alphabetically.
5. **`--current` output** — Reads `.active-profile`, prints name, exits 0; if missing, prints message and exits non-zero.
6. **`.active-profile` write** — `--profile foo` writes `foo` to `.active-profile`.
7. **Mutual exclusion** — `--profile foo --config bar.yaml` errors.
8. **Regression: migrated qwen-default produces same compose** — Generate from `models.yaml` (pre-migration) and from `profiles/qwen-default.yaml` (post-migration); assert the resulting compose dicts are equal modulo ordering.

Existing tests for `validate_config()` and `generate_compose()` remain unchanged — those functions don't know about profiles.

No tests for the EXAONE Dockerfile (it's a build artifact, not Python code). A manual smoke test step in `profiles/README.md` documents the verification flow: build image → run profile → curl `/v1/models`.

## Risks and Open Questions

1. **EXAONE custom image staleness** — The transformers fork is pinned to a branch, not a SHA. Branch updates could silently break the build. *Mitigation:* the Dockerfile's import sanity check catches gross breakage; a follow-up could pin to a SHA.
2. **Profile drift** — Each profile being self-contained means a global parameter (e.g. `model_base_path`) must be updated in every profile if it changes. *Accepted:* this is the explicit trade-off for profile independence and the user prefers it over inheritance.
3. **`.active-profile` is local state** — Two users on the same box could overwrite each other's active profile. *Accepted:* this is single-user infrastructure.
4. **Unknown gemma/nemotron model paths** — The exact `model_id` and HuggingFace paths for `gemma4-31b-it` and `nemotron-nano` need confirmation before the profile can actually run. The implementation plan should flag this as a prerequisite, with TODO placeholders in the profile file.

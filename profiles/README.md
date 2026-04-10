# Model Profiles

Each `*.yaml` file in this directory is a complete, named serving configuration. Profiles are independent of each other — there is no inheritance or shared base.

## Listing & switching

```bash
# List available profiles
python generate.py --list

# Generate docker-compose.yml from a profile
python generate.py --profile qwen-default

# Show which profile was last activated
python generate.py --current

# Bring up the stack
docker compose up -d
```

The last-used profile is recorded in `.active-profile` (gitignored) so re-running `python generate.py` with no arguments uses the same profile.

## Adding a new profile

1. Copy an existing profile file as a starting point.
2. Edit the `models:` section. Each model entry needs: `model_id`, `model_path`, `port`, `gpus`, `tensor_parallel`, `dtype`, `max_model_len`, `gpu_memory_utilization`, `max_num_seqs`, `max_num_batched_tokens`, `swap_space`.
3. Make sure no two enabled models in the same profile share a GPU or a port — `generate.py` validates this.
4. `tensor_parallel` must equal the number of GPUs assigned.
5. Run `python generate.py --profile <name>` to validate and generate `docker-compose.yml`.

## Custom vLLM images

Some models require a vLLM image with extra dependencies. Set `global.vllm_image` to a locally-built tag and build the image first.

### EXAONE-4.5-33B

EXAONE-4.5 requires a transformers fork that isn't in the upstream vLLM image yet:

```bash
docker build -t vllm-exaone:latest docker/vllm-exaone/
python generate.py --profile exaone-4.5-33b
docker compose up -d
```

When upstream vLLM gains EXAONE-4.5 support, switch the profile back to `vllm/vllm-openai:latest` and delete `docker/vllm-exaone/`.

## Why profiles instead of `enabled: true/false`?

The previous setup used a single `models.yaml` with per-model `enabled` flags. Switching between Qwen, Gemma, and EXAONE setups meant editing one file and losing track of which combinations had previously worked. Profiles solve this by making each configuration a first-class file.

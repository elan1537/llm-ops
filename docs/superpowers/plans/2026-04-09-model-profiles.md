# Model Profiles Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the single `models.yaml` + `enabled` flag pattern with a `profiles/` directory of complete, named serving configurations. Add Gemma+Nemotron and EXAONE-4.5-33B profiles, including a custom vLLM image for EXAONE.

**Architecture:** Each profile is a complete `models.yaml`-shaped file under `profiles/`. `generate.py` gains `--profile` / `--list` / `--current` flags and resolves profile paths relative to the script directory. The active profile name is tracked in `.active-profile` (gitignored). The gateway container mounts the active profile file as `/app/models.yaml` so the gateway code is untouched. EXAONE uses a thin custom Dockerfile that layers a transformers fork on top of `vllm/vllm-openai:latest`.

**Tech Stack:** Python 3, PyYAML, pytest, Docker, vLLM.

**Spec:** `docs/superpowers/specs/2026-04-09-model-profiles-design.md`

---

## File Structure

| File | Responsibility | Action |
|------|---------------|--------|
| `generate.py` | Resolve profile, validate, emit compose, manage `.active-profile` | Modify |
| `tests/test_generate.py` | Tests for new profile logic + cleanup of stale end-to-end test | Modify |
| `profiles/qwen-default.yaml` | Migrated current 2-model setup | Create |
| `profiles/qwen-122b.yaml` | Standalone 122B profile | Create |
| `profiles/qwen-35b-claude.yaml` | Standalone 35B Claude-distilled profile | Create |
| `profiles/gemma-nemotron.yaml` | New gemma4-31b-it + nemotron-nano | Create |
| `profiles/exaone-4.5-33b.yaml` | New EXAONE profile (custom image) | Create |
| `profiles/README.md` | Profile authoring guide + EXAONE build steps | Create |
| `docker/vllm-exaone/Dockerfile` | Custom vLLM image with EXAONE transformers fork | Create |
| `.gitignore` | Ignore `.active-profile` | Modify |
| `models.yaml` | Removed at end after verification | Delete |

**Decisions locked here:**

1. **Profile path resolution** — `profiles/` is resolved relative to the `generate.py` script location (`Path(__file__).parent / "profiles"`), not the current working directory. This makes `python /home/separk/workspace/infra/generate.py --profile foo` work from any CWD.
2. **Gateway mount** — `generate.py` writes `./profiles/<active>.yaml:/app/models.yaml:ro` into the compose file's gateway service. The gateway container code is unchanged.
3. **Regression test method** — `yaml.safe_load(generate_compose(old)) == yaml.safe_load(generate_compose(new))` (parsed dict equality).
4. **Stale test cleanup** — `tests/test_generate.py:144` (`test_full_pipeline_with_real_config`) is deleted in Task 7 and replaced by the regression test in Task 8 — the new test exercises the same end-to-end path with a profile rather than `models.yaml`.

---

## Task 1: Add `.active-profile` to .gitignore

**Files:**
- Modify: `.gitignore`

- [ ] **Step 1: Add the entry**

Edit `.gitignore` and add a new line at the end:

```
.active-profile
```

- [ ] **Step 2: Verify**

Run: `grep .active-profile .gitignore`
Expected output: `.active-profile`

- [ ] **Step 3: Commit**

```bash
git add .gitignore
git commit -m "chore: gitignore .active-profile"
```

---

## Task 2: Add `load_profile` with script-relative resolution

**Files:**
- Modify: `generate.py` (add new function near top of file, after `load_config`)
- Test: `tests/test_generate.py` (add new test class `TestLoadProfile`)

- [ ] **Step 1: Write the failing test**

Append this class to `tests/test_generate.py`:

```python
class TestLoadProfile:
    def test_loads_profile_from_profiles_dir(self, tmp_path, monkeypatch):
        from generate import load_profile
        import generate as gen_module
        profiles_dir = tmp_path / "profiles"
        profiles_dir.mkdir()
        data = {
            "global": {"model_base_path": "/mnt/models", "vllm_image": "vllm/vllm-openai:latest", "gateway_port": 8000, "api_key": ""},
            "models": {"m": {"enabled": True, "model_id": "org/m", "model_path": "m", "port": 8001, "gpus": [0], "tensor_parallel": 1, "dtype": "bfloat16", "quantization": None, "max_model_len": 8192, "gpu_memory_utilization": 0.9, "max_num_seqs": 64, "max_num_batched_tokens": 8192, "swap_space": 4, "extra_args": []}},
        }
        (profiles_dir / "myprofile.yaml").write_text(yaml.dump(data))
        monkeypatch.setattr(gen_module, "PROFILES_DIR", profiles_dir)
        config = load_profile("myprofile")
        assert config["global"]["gateway_port"] == 8000
        assert "m" in config["models"]

    def test_missing_profile_raises_with_available_list(self, tmp_path, monkeypatch, capsys):
        from generate import load_profile
        import generate as gen_module
        profiles_dir = tmp_path / "profiles"
        profiles_dir.mkdir()
        (profiles_dir / "alpha.yaml").write_text("global: {}\nmodels: {}\n")
        (profiles_dir / "beta.yaml").write_text("global: {}\nmodels: {}\n")
        monkeypatch.setattr(gen_module, "PROFILES_DIR", profiles_dir)
        with pytest.raises(SystemExit):
            load_profile("nonexistent")
        err = capsys.readouterr().err
        assert "alpha" in err and "beta" in err

    def test_invalid_profile_name_rejected(self, tmp_path, monkeypatch):
        from generate import load_profile
        import generate as gen_module
        monkeypatch.setattr(gen_module, "PROFILES_DIR", tmp_path)
        with pytest.raises(SystemExit):
            load_profile("../etc/passwd")
        with pytest.raises(SystemExit):
            load_profile("Has/Slash")
        with pytest.raises(SystemExit):
            load_profile("UPPER")
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cd /home/separk/workspace/infra && python -m pytest tests/test_generate.py::TestLoadProfile -v`
Expected: FAIL with `ImportError: cannot import name 'load_profile'`.

- [ ] **Step 3: Add `PROFILES_DIR` constant and `load_profile` to `generate.py`**

After the imports in `generate.py` (after the `import yaml` line), add:

```python
PROFILES_DIR = Path(__file__).resolve().parent / "profiles"
_PROFILE_NAME_RE = __import__("re").compile(r"^[a-z0-9][a-z0-9.-]*$")
```

After the existing `load_config` function, add:

```python
def load_profile(name: str) -> dict:
    if not _PROFILE_NAME_RE.match(name):
        print(f"Error: invalid profile name '{name}' (lowercase letters, digits, dots, hyphens only)", file=sys.stderr)
        sys.exit(1)
    profile_path = PROFILES_DIR / f"{name}.yaml"
    if not profile_path.exists():
        available = sorted(p.stem for p in PROFILES_DIR.glob("*.yaml"))
        print(f"Error: profile '{name}' not found in {PROFILES_DIR}", file=sys.stderr)
        if available:
            print(f"Available profiles: {', '.join(available)}", file=sys.stderr)
        else:
            print("No profiles available.", file=sys.stderr)
        sys.exit(1)
    return load_config(str(profile_path))
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `cd /home/separk/workspace/infra && python -m pytest tests/test_generate.py::TestLoadProfile -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add generate.py tests/test_generate.py
git commit -m "feat(generate): add load_profile with script-relative resolution"
```

---

## Task 3: Add `.active-profile` read/write helpers

**Files:**
- Modify: `generate.py`
- Test: `tests/test_generate.py` (new class `TestActiveProfile`)

- [ ] **Step 1: Write the failing test**

Append this class to `tests/test_generate.py`:

```python
class TestActiveProfile:
    def test_write_then_read(self, tmp_path, monkeypatch):
        from generate import write_active_profile, read_active_profile
        import generate as gen_module
        active_path = tmp_path / ".active-profile"
        monkeypatch.setattr(gen_module, "ACTIVE_PROFILE_PATH", active_path)
        write_active_profile("foo")
        assert read_active_profile() == "foo"

    def test_read_missing_returns_none(self, tmp_path, monkeypatch):
        from generate import read_active_profile
        import generate as gen_module
        monkeypatch.setattr(gen_module, "ACTIVE_PROFILE_PATH", tmp_path / "nope")
        assert read_active_profile() is None
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cd /home/separk/workspace/infra && python -m pytest tests/test_generate.py::TestActiveProfile -v`
Expected: FAIL with `ImportError: cannot import name 'write_active_profile'`.

- [ ] **Step 3: Add helpers to `generate.py`**

After the `PROFILES_DIR` line, add:

```python
ACTIVE_PROFILE_PATH = Path(__file__).resolve().parent / ".active-profile"
```

After `load_profile`, add:

```python
def write_active_profile(name: str) -> None:
    ACTIVE_PROFILE_PATH.write_text(name + "\n")


def read_active_profile() -> str | None:
    if not ACTIVE_PROFILE_PATH.exists():
        return None
    return ACTIVE_PROFILE_PATH.read_text().strip() or None
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `cd /home/separk/workspace/infra && python -m pytest tests/test_generate.py::TestActiveProfile -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add generate.py tests/test_generate.py
git commit -m "feat(generate): add .active-profile read/write helpers"
```

---

## Task 4: Update gateway mount to use active profile path

**Files:**
- Modify: `generate.py` (`generate_compose` function, gateway service block)
- Test: `tests/test_generate.py` (add tests in existing `TestGenerateCompose` class)

- [ ] **Step 1: Write the failing test**

Add these methods to the existing `TestGenerateCompose` class in `tests/test_generate.py`:

```python
    def test_gateway_mount_uses_active_profile_path(self):
        from generate import generate_compose
        config = self._base_config()
        compose_yaml = generate_compose(config, profile_name="qwen-default")
        parsed = yaml.safe_load(compose_yaml)
        volumes = parsed["services"]["gateway"]["volumes"]
        assert "./profiles/qwen-default.yaml:/app/models.yaml:ro" in volumes

    def test_gateway_mount_falls_back_to_models_yaml_when_no_profile(self):
        from generate import generate_compose
        parsed = yaml.safe_load(generate_compose(self._base_config()))
        volumes = parsed["services"]["gateway"]["volumes"]
        assert "./models.yaml:/app/models.yaml:ro" in volumes
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cd /home/separk/workspace/infra && python -m pytest tests/test_generate.py::TestGenerateCompose::test_gateway_mount_uses_active_profile_path -v`
Expected: FAIL with `TypeError: generate_compose() got an unexpected keyword argument 'profile_name'`.

- [ ] **Step 3: Update `generate_compose` signature and gateway block**

In `generate.py`, change the `generate_compose` function. Replace the existing signature line:

```python
def generate_compose(config: dict) -> str:
```

with:

```python
def generate_compose(config: dict, profile_name: str | None = None) -> str:
```

Then in the gateway service block inside the same function, replace the line:

```python
        "volumes": ["./models.yaml:/app/models.yaml:ro"],
```

with:

```python
        "volumes": [
            f"./profiles/{profile_name}.yaml:/app/models.yaml:ro"
            if profile_name
            else "./models.yaml:/app/models.yaml:ro"
        ],
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd /home/separk/workspace/infra && python -m pytest tests/test_generate.py::TestGenerateCompose -v`
Expected: all tests in `TestGenerateCompose` pass (existing + 2 new = 13 total).

- [ ] **Step 5: Commit**

```bash
git add generate.py tests/test_generate.py
git commit -m "feat(generate): mount active profile file as gateway models.yaml"
```

---

## Task 5: Wire up `--profile`, `--list`, `--current` in CLI

**Files:**
- Modify: `generate.py` (`main` function)
- Test: `tests/test_generate.py` (new class `TestCLI`)

- [ ] **Step 1: Write the failing tests**

Append this class to `tests/test_generate.py`:

```python
class TestCLI:
    def _setup_profiles(self, tmp_path, monkeypatch):
        import generate as gen_module
        profiles_dir = tmp_path / "profiles"
        profiles_dir.mkdir()
        data = {
            "global": {"model_base_path": str(tmp_path / "models"), "vllm_image": "vllm/vllm-openai:latest", "gateway_port": 8000, "api_key": ""},
            "models": {"m": {"enabled": True, "model_id": "org/m", "model_path": "m", "port": 8001, "gpus": [0], "tensor_parallel": 1, "dtype": "bfloat16", "quantization": None, "max_model_len": 8192, "gpu_memory_utilization": 0.9, "max_num_seqs": 64, "max_num_batched_tokens": 8192, "swap_space": 4, "extra_args": []}},
        }
        (profiles_dir / "alpha.yaml").write_text(yaml.dump(data))
        (profiles_dir / "beta.yaml").write_text(yaml.dump(data))
        (tmp_path / "models").mkdir()
        (tmp_path / "models" / "m").mkdir()
        active = tmp_path / ".active-profile"
        monkeypatch.setattr(gen_module, "PROFILES_DIR", profiles_dir)
        monkeypatch.setattr(gen_module, "ACTIVE_PROFILE_PATH", active)
        return profiles_dir, active

    def test_profile_flag_writes_active_and_compose(self, tmp_path, monkeypatch):
        from generate import main
        _, active = self._setup_profiles(tmp_path, monkeypatch)
        output = tmp_path / "compose.yml"
        monkeypatch.setattr("sys.argv", ["generate.py", "--profile", "alpha", "--output", str(output)])
        main()
        assert active.read_text().strip() == "alpha"
        parsed = yaml.safe_load(output.read_text())
        assert "./profiles/alpha.yaml:/app/models.yaml:ro" in parsed["services"]["gateway"]["volumes"]

    def test_no_args_uses_active_profile(self, tmp_path, monkeypatch):
        from generate import main
        _, active = self._setup_profiles(tmp_path, monkeypatch)
        active.write_text("beta\n")
        output = tmp_path / "compose.yml"
        monkeypatch.setattr("sys.argv", ["generate.py", "--output", str(output)])
        main()
        parsed = yaml.safe_load(output.read_text())
        assert "./profiles/beta.yaml:/app/models.yaml:ro" in parsed["services"]["gateway"]["volumes"]

    def test_no_args_no_active_errors(self, tmp_path, monkeypatch, capsys):
        from generate import main
        self._setup_profiles(tmp_path, monkeypatch)
        monkeypatch.setattr("sys.argv", ["generate.py", "--output", str(tmp_path / "compose.yml")])
        with pytest.raises(SystemExit):
            main()
        err = capsys.readouterr().err
        assert "alpha" in err and "beta" in err

    def test_list_prints_profiles(self, tmp_path, monkeypatch, capsys):
        from generate import main
        self._setup_profiles(tmp_path, monkeypatch)
        monkeypatch.setattr("sys.argv", ["generate.py", "--list"])
        main()
        out = capsys.readouterr().out
        assert "alpha" in out and "beta" in out

    def test_current_prints_active(self, tmp_path, monkeypatch, capsys):
        from generate import main
        _, active = self._setup_profiles(tmp_path, monkeypatch)
        active.write_text("alpha\n")
        monkeypatch.setattr("sys.argv", ["generate.py", "--current"])
        main()
        assert "alpha" in capsys.readouterr().out

    def test_current_when_no_active_errors(self, tmp_path, monkeypatch):
        from generate import main
        self._setup_profiles(tmp_path, monkeypatch)
        monkeypatch.setattr("sys.argv", ["generate.py", "--current"])
        with pytest.raises(SystemExit):
            main()

    def test_profile_and_config_mutually_exclusive(self, tmp_path, monkeypatch):
        from generate import main
        self._setup_profiles(tmp_path, monkeypatch)
        monkeypatch.setattr("sys.argv", ["generate.py", "--profile", "alpha", "--config", "models.yaml"])
        with pytest.raises(SystemExit):
            main()
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cd /home/separk/workspace/infra && python -m pytest tests/test_generate.py::TestCLI -v`
Expected: failures (CLI doesn't support these flags yet).

- [ ] **Step 3: Replace the `main()` function in `generate.py`**

Replace the entire existing `main()` function with:

```python
def main():
    parser = argparse.ArgumentParser(description="Generate docker-compose.yml from a model profile")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--profile", help="Name of profile under profiles/ to use")
    source.add_argument("--config", help="(legacy) explicit config file path")
    parser.add_argument("--output", default="docker-compose.yml", help="Output path")
    parser.add_argument("--list", action="store_true", help="List available profiles and exit")
    parser.add_argument("--current", action="store_true", help="Print currently active profile and exit")
    args = parser.parse_args()

    if args.list:
        available = sorted(p.stem for p in PROFILES_DIR.glob("*.yaml"))
        if not available:
            print(f"No profiles in {PROFILES_DIR}")
        else:
            for name in available:
                print(name)
        return

    if args.current:
        current = read_active_profile()
        if current is None:
            print("No active profile set. Run with --profile <name>.", file=sys.stderr)
            sys.exit(1)
        print(current)
        return

    profile_name: str | None = None
    if args.profile:
        config = load_profile(args.profile)
        profile_name = args.profile
    elif args.config:
        config = load_config(args.config)
    else:
        active = read_active_profile()
        if active is None:
            available = sorted(p.stem for p in PROFILES_DIR.glob("*.yaml"))
            print("Error: no profile specified and no active profile set.", file=sys.stderr)
            if available:
                print(f"Available profiles: {', '.join(available)}", file=sys.stderr)
                print("Run: python generate.py --profile <name>", file=sys.stderr)
            sys.exit(1)
        config = load_profile(active)
        profile_name = active

    validate_config(config)
    base_path = Path(config["global"]["model_base_path"])
    for name, model in _enabled_models(config).items():
        model_dir = base_path / model["model_path"]
        if not model_dir.exists():
            print(f"Warning: Model path not found: {model_dir} (model: {name})", file=sys.stderr)
    content = generate_compose(config, profile_name=profile_name)
    with open(args.output, "w") as f:
        f.write(content)
    if profile_name:
        write_active_profile(profile_name)
    models = _enabled_models(config)
    label = f"profile '{profile_name}'" if profile_name else f"config {args.config}"
    print(f"Generated {args.output} from {label} with {len(models)} model(s):")
    for name, model in models.items():
        print(f"  - {name}: GPU {model['gpus']}, port {model['port']}")
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd /home/separk/workspace/infra && python -m pytest tests/test_generate.py::TestCLI -v`
Expected: 7 passed.

- [ ] **Step 5: Commit**

```bash
git add generate.py tests/test_generate.py
git commit -m "feat(generate): add --profile, --list, --current CLI flags"
```

---

## Task 6: Migrate existing models.yaml into profile files

**Files:**
- Create: `profiles/qwen-default.yaml`
- Create: `profiles/qwen-122b.yaml`
- Create: `profiles/qwen-35b-claude.yaml`

These files contain the same content blocks already in `models.yaml`. Each one is a complete config (`global` + `models`) with only the relevant model(s) enabled.

- [ ] **Step 1: Create `profiles/qwen-default.yaml`**

Write this file at `profiles/qwen-default.yaml`:

```yaml
global:
  model_base_path: /home/separk/workspace/pungkook/models
  vllm_image: vllm/vllm-openai:latest
  gateway_port: 8000
  api_key: ""

models:
  qwen3.5-27b:
    enabled: true
    model_id: Qwen/Qwen3.5-27B
    model_path: Qwen3.5-27B
    port: 8001
    gpus: [0, 1]
    tensor_parallel: 2
    dtype: bfloat16
    quantization: null
    max_model_len: 131072
    gpu_memory_utilization: 0.92
    max_num_seqs: 64
    max_num_batched_tokens: 131072
    swap_space: 8
    extra_args:
      - "--trust-remote-code"
      - '--limit-mm-per-prompt={"image":10}'

  qwen3.5-27b-claude:
    enabled: true
    model_id: Jackrong/Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled
    model_path: Qwen3.5-27B-Claude-Distilled
    port: 8002
    gpus: [2]
    tensor_parallel: 1
    dtype: bfloat16
    quantization: null
    max_model_len: 32768
    gpu_memory_utilization: 0.92
    max_num_seqs: 64
    max_num_batched_tokens: 32768
    swap_space: 4
    extra_args:
      - "--trust-remote-code"
      - '--limit-mm-per-prompt={"image":5}'
```

- [ ] **Step 2: Create `profiles/qwen-122b.yaml`**

Write this file at `profiles/qwen-122b.yaml`:

```yaml
global:
  model_base_path: /home/separk/workspace/pungkook/models
  vllm_image: vllm/vllm-openai:latest
  gateway_port: 8000
  api_key: ""

models:
  qwen3.5-122b:
    enabled: true
    model_id: Qwen/Qwen3.5-122B-A10B-GPTQ-Int4
    model_path: Qwen3.5-122B-A10B-GPTQ-Int4
    port: 8001
    gpus: [0, 1]
    tensor_parallel: 2
    dtype: float16
    quantization: gptq
    max_model_len: 32768
    gpu_memory_utilization: 0.92
    max_num_seqs: 64
    max_num_batched_tokens: 32768
    swap_space: 4
    extra_args:
      - "--trust-remote-code"
      - '--limit-mm-per-prompt={"image":5}'
```

- [ ] **Step 3: Create `profiles/qwen-35b-claude.yaml`**

Write this file at `profiles/qwen-35b-claude.yaml`:

```yaml
global:
  model_base_path: /home/separk/workspace/pungkook/models
  vllm_image: vllm/vllm-openai:latest
  gateway_port: 8000
  api_key: ""

models:
  qwen3.5-35b-claude:
    enabled: true
    model_id: Jackrong/Qwen3.5-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled
    model_path: Qwen3.5-35B-A3B-Claude-Distilled
    port: 8001
    gpus: [2, 3]
    tensor_parallel: 2
    dtype: bfloat16
    quantization: null
    max_model_len: 131072
    gpu_memory_utilization: 0.92
    max_num_seqs: 64
    max_num_batched_tokens: 131072
    swap_space: 4
    extra_args:
      - "--trust-remote-code"
      - '--limit-mm-per-prompt={"image":5}'
```

Note: `qwen3.5-35b-claude` originally used port 8003, but as a standalone profile it can use 8001 since no other model is in this profile. (If it must coexist with another profile, that's done by creating a third combined profile.)

- [ ] **Step 4: Smoke-test profile loading**

Run: `cd /home/separk/workspace/infra && python generate.py --list`
Expected output (sorted): `qwen-122b`, `qwen-35b-claude`, `qwen-default`

Run: `cd /home/separk/workspace/infra && python generate.py --profile qwen-default --output /tmp/check.yml`
Expected: prints "Generated /tmp/check.yml from profile 'qwen-default' with 2 model(s):" and writes a valid compose file.

- [ ] **Step 5: Commit**

```bash
git add profiles/qwen-default.yaml profiles/qwen-122b.yaml profiles/qwen-35b-claude.yaml
git commit -m "feat(profiles): migrate models.yaml entries into named profile files"
```

---

## Task 7: Delete stale `test_full_pipeline_with_real_config`

The existing `TestEndToEnd.test_full_pipeline_with_real_config` references `qwen3.5-35b` (which doesn't exist in `models.yaml`) and is already broken independent of this work. We replace it with a profile-based regression test in Task 8.

**Files:**
- Modify: `tests/test_generate.py`

- [ ] **Step 1: Verify the test is currently broken (for the record)**

Run: `cd /home/separk/workspace/infra && python -m pytest tests/test_generate.py::TestEndToEnd -v`
Expected: FAIL (asserts `qwen3.5-35b` in services, but it's not).

- [ ] **Step 2: Delete the `TestEndToEnd` class**

In `tests/test_generate.py`, remove the entire `TestEndToEnd` class (currently at lines 143-168 in the pre-edit file — find it by searching for `class TestEndToEnd`). Delete the class header and all its methods.

- [ ] **Step 3: Run the rest of the tests**

Run: `cd /home/separk/workspace/infra && python -m pytest tests/test_generate.py -v`
Expected: all remaining tests pass (no `TestEndToEnd` collected).

- [ ] **Step 4: Commit**

```bash
git add tests/test_generate.py
git commit -m "test(generate): drop stale TestEndToEnd referencing removed qwen3.5-35b"
```

---

## Task 8: Add migration regression test (dict-equality)

This test verifies that loading the migrated `qwen-default` profile produces the same compose dict (modulo the gateway volume mount) as loading the original `models.yaml`.

**Files:**
- Modify: `tests/test_generate.py` (add new class `TestMigrationRegression`)

- [ ] **Step 1: Write the failing test**

Append this class to `tests/test_generate.py`:

```python
class TestMigrationRegression:
    def test_qwen_default_profile_matches_models_yaml(self):
        """Loading qwen-default.yaml produces the same services dict as models.yaml,
        ignoring the gateway volume mount which intentionally differs."""
        from generate import load_config, load_profile, generate_compose
        legacy = load_config("models.yaml")
        # Disable models that aren't in qwen-default profile
        for name in list(legacy["models"].keys()):
            if name not in ("qwen3.5-27b", "qwen3.5-27b-claude"):
                legacy["models"][name]["enabled"] = False
        legacy_dict = yaml.safe_load(generate_compose(legacy))

        profile = load_profile("qwen-default")
        profile_dict = yaml.safe_load(generate_compose(profile, profile_name="qwen-default"))

        # Strip gateway volumes (they differ by design)
        legacy_dict["services"]["gateway"].pop("volumes", None)
        profile_dict["services"]["gateway"].pop("volumes", None)

        assert legacy_dict == profile_dict
```

- [ ] **Step 2: Run the test to verify it passes immediately**

Run: `cd /home/separk/workspace/infra && python -m pytest tests/test_generate.py::TestMigrationRegression -v`
Expected: PASS. (If it fails, the migration in Task 6 introduced a drift — fix `profiles/qwen-default.yaml` until this test passes.)

- [ ] **Step 3: Commit**

```bash
git add tests/test_generate.py
git commit -m "test(generate): regression test for qwen-default profile vs models.yaml"
```

---

## Task 9: Custom vLLM Dockerfile for EXAONE

**Files:**
- Create: `docker/vllm-exaone/Dockerfile`

- [ ] **Step 1: Create the directory and Dockerfile**

Write this file at `docker/vllm-exaone/Dockerfile`:

```dockerfile
FROM vllm/vllm-openai:latest

# EXAONE-4.5 requires a transformers fork that has the architecture wired in.
# Track upstream vLLM releases — when EXAONE-4.5 lands in mainline transformers,
# this layer can be removed and the profile can switch back to vllm/vllm-openai:latest.
RUN pip install --no-deps --force-reinstall \
    git+https://github.com/nuxlear/transformers.git@add-exaone4_5

# Sanity check: transformers must still import after the swap.
RUN python -c "import transformers; print('transformers', transformers.__version__)"
```

- [ ] **Step 2: Verify the file is in place**

Run: `ls /home/separk/workspace/infra/docker/vllm-exaone/Dockerfile`
Expected: the path is listed.

- [ ] **Step 3: Commit**

```bash
git add docker/vllm-exaone/Dockerfile
git commit -m "feat(docker): custom vLLM image with EXAONE transformers fork"
```

Note: building the image (`docker build -t vllm-exaone:latest docker/vllm-exaone/`) is documented in `profiles/README.md` (Task 11) and is run manually before first use of the EXAONE profile, not as part of this plan's automated test surface.

---

## Task 10: New profile — `gemma-nemotron`

**Files:**
- Create: `profiles/gemma-nemotron.yaml`

- [ ] **Step 1: Create the profile**

Write this file at `profiles/gemma-nemotron.yaml`:

```yaml
global:
  model_base_path: /home/separk/workspace/pungkook/models
  vllm_image: vllm/vllm-openai:latest
  gateway_port: 8000
  api_key: ""

models:
  # TODO: confirm exact HuggingFace IDs and local model_path values before first run.
  gemma4-31b-it:
    enabled: true
    model_id: google/gemma-4-31b-it
    model_path: gemma-4-31b-it
    port: 8001
    gpus: [0, 1]
    tensor_parallel: 2
    dtype: bfloat16
    quantization: null
    max_model_len: 65536
    gpu_memory_utilization: 0.92
    max_num_seqs: 64
    max_num_batched_tokens: 65536
    swap_space: 8
    extra_args:
      - "--trust-remote-code"

  nemotron-nano:
    enabled: true
    model_id: nvidia/Nemotron-Nano
    model_path: Nemotron-Nano
    port: 8002
    gpus: [2]
    tensor_parallel: 1
    dtype: bfloat16
    quantization: null
    max_model_len: 32768
    gpu_memory_utilization: 0.92
    max_num_seqs: 64
    max_num_batched_tokens: 32768
    swap_space: 4
    extra_args:
      - "--trust-remote-code"
```

- [ ] **Step 2: Validate the profile loads and validates**

Run: `cd /home/separk/workspace/infra && python generate.py --profile gemma-nemotron --output /tmp/check-gemma.yml`
Expected: prints "Generated ... with 2 model(s)" and a model-path warning for any directory that doesn't exist on disk yet (warning is acceptable at this stage — the model files don't have to exist for the compose file to generate).

- [ ] **Step 3: Commit**

```bash
git add profiles/gemma-nemotron.yaml
git commit -m "feat(profiles): add gemma-nemotron profile (TODO: confirm HF IDs)"
```

---

## Task 11: New profile — `exaone-4.5-33b`

**Files:**
- Create: `profiles/exaone-4.5-33b.yaml`

- [ ] **Step 1: Create the profile**

Write this file at `profiles/exaone-4.5-33b.yaml`:

```yaml
global:
  model_base_path: /home/separk/workspace/pungkook/models
  # Custom image — build first with: docker build -t vllm-exaone:latest docker/vllm-exaone/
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
    # HF advertises 262144 but 33B BF16 weights leave little KV-cache headroom
    # on 2x A100-40GB. 64K is conservative; tune upward after observing usage.
    max_model_len: 65536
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

- [ ] **Step 2: Validate the profile loads**

Run: `cd /home/separk/workspace/infra && python generate.py --profile exaone-4.5-33b --output /tmp/check-exaone.yml`
Expected: prints "Generated ... with 1 model(s)" and a model-path warning if the model isn't downloaded yet (acceptable).

- [ ] **Step 3: Commit**

```bash
git add profiles/exaone-4.5-33b.yaml
git commit -m "feat(profiles): add exaone-4.5-33b profile with custom vllm image"
```

---

## Task 12: `profiles/README.md`

**Files:**
- Create: `profiles/README.md`

- [ ] **Step 1: Write the README**

Write this file at `profiles/README.md`:

````markdown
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
````

- [ ] **Step 2: Commit**

```bash
git add profiles/README.md
git commit -m "docs(profiles): add profile authoring guide and EXAONE build steps"
```

---

## Task 13: Remove legacy `models.yaml`

This is the final cleanup step. Run only after the regression test in Task 8 has passed and after manually confirming `python generate.py --profile qwen-default` produces a working compose file.

**Files:**
- Delete: `models.yaml`
- Modify: `tests/test_generate.py` (the regression test in Task 8 references `models.yaml` and must be updated)

- [ ] **Step 1: Update the regression test to load from a fixture instead of the live file**

Before deleting `models.yaml`, the regression test in Task 8 must be self-contained so it doesn't depend on a deleted file.

In `tests/test_generate.py`, replace the body of `TestMigrationRegression.test_qwen_default_profile_matches_models_yaml` with a version that uses an inline fixture:

```python
class TestMigrationRegression:
    def test_qwen_default_profile_matches_legacy_shape(self):
        """Loading qwen-default.yaml produces the same services dict as the
        pre-migration models.yaml shape, ignoring the gateway volume mount."""
        from generate import load_profile, generate_compose
        legacy_data = {
            "global": {
                "model_base_path": "/home/separk/workspace/pungkook/models",
                "vllm_image": "vllm/vllm-openai:latest",
                "gateway_port": 8000,
                "api_key": "",
            },
            "models": {
                "qwen3.5-27b": {
                    "enabled": True,
                    "model_id": "Qwen/Qwen3.5-27B",
                    "model_path": "Qwen3.5-27B",
                    "port": 8001,
                    "gpus": [0, 1],
                    "tensor_parallel": 2,
                    "dtype": "bfloat16",
                    "quantization": None,
                    "max_model_len": 131072,
                    "gpu_memory_utilization": 0.92,
                    "max_num_seqs": 64,
                    "max_num_batched_tokens": 131072,
                    "swap_space": 8,
                    "extra_args": ["--trust-remote-code", '--limit-mm-per-prompt={"image":10}'],
                },
                "qwen3.5-27b-claude": {
                    "enabled": True,
                    "model_id": "Jackrong/Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled",
                    "model_path": "Qwen3.5-27B-Claude-Distilled",
                    "port": 8002,
                    "gpus": [2],
                    "tensor_parallel": 1,
                    "dtype": "bfloat16",
                    "quantization": None,
                    "max_model_len": 32768,
                    "gpu_memory_utilization": 0.92,
                    "max_num_seqs": 64,
                    "max_num_batched_tokens": 32768,
                    "swap_space": 4,
                    "extra_args": ["--trust-remote-code", '--limit-mm-per-prompt={"image":5}'],
                },
            },
        }
        legacy_dict = yaml.safe_load(generate_compose(legacy_data))
        profile = load_profile("qwen-default")
        profile_dict = yaml.safe_load(generate_compose(profile, profile_name="qwen-default"))
        legacy_dict["services"]["gateway"].pop("volumes", None)
        profile_dict["services"]["gateway"].pop("volumes", None)
        assert legacy_dict == profile_dict
```

- [ ] **Step 2: Run the updated regression test**

Run: `cd /home/separk/workspace/infra && python -m pytest tests/test_generate.py::TestMigrationRegression -v`
Expected: PASS.

- [ ] **Step 3: Run the entire test suite**

Run: `cd /home/separk/workspace/infra && python -m pytest tests/test_generate.py -v`
Expected: all tests pass.

- [ ] **Step 4: Manually verify end-to-end profile activation**

Run: `cd /home/separk/workspace/infra && python generate.py --profile qwen-default`
Expected: writes `docker-compose.yml`, prints "Generated docker-compose.yml from profile 'qwen-default' with 2 model(s):" plus the per-model summary.

Inspect the generated file: `python generate.py --current`
Expected: prints `qwen-default`.

- [ ] **Step 5: Delete `models.yaml`**

```bash
git rm models.yaml
```

- [ ] **Step 6: Commit**

```bash
git add tests/test_generate.py
git commit -m "refactor: remove legacy models.yaml — profiles are now the source of truth"
```

---

## Task 14: Final full-suite verification

**Files:** none

- [ ] **Step 1: Run the full test suite**

Run: `cd /home/separk/workspace/infra && python -m pytest tests/ -v`
Expected: all tests pass.

- [ ] **Step 2: Validate every profile generates a compose file**

Run for each profile name returned by `python generate.py --list`:

```bash
for p in $(python generate.py --list); do
  echo "=== $p ==="
  python generate.py --profile "$p" --output "/tmp/compose-$p.yml" || exit 1
done
```

Expected: all profiles generate without errors. Model-path warnings for not-yet-downloaded models are acceptable.

- [ ] **Step 3: Confirm `--list` and `--current` work**

Run: `python generate.py --list`
Expected: 5 lines: `exaone-4.5-33b`, `gemma-nemotron`, `qwen-122b`, `qwen-35b-claude`, `qwen-default`.

Run: `python generate.py --current`
Expected: prints whichever profile was last generated (will be `qwen-default` if Task 13 was the last manual step).

- [ ] **Step 4: No commit needed** — verification only.

---

## Self-Review Notes

- **Spec coverage:** All sections of the spec are addressed:
  - Directory structure (Tasks 6, 9-12)
  - Profile file format (Tasks 6, 10-11)
  - CLI changes — `--profile`, `--list`, `--current`, no-arg fallback (Task 5)
  - Active profile tracking (Tasks 1, 3)
  - Validation reuse + new validation (Task 2)
  - Migration plan (Tasks 6, 8, 13)
  - EXAONE custom image (Task 9)
  - All four error-handling table rows (Tasks 2, 5)
  - All eight test items from spec (Tasks 2, 3, 4, 5, 7, 8)
- **Advisory points from spec review:** All four addressed:
  - Gateway models.yaml mount → Task 4
  - Stale `test_full_pipeline_with_real_config` cleanup → Task 7
  - Dict-equality regression test → Task 8 (and refactored in Task 13)
  - `profiles/` path resolution (script-relative) → Task 2 via `Path(__file__).resolve().parent / "profiles"`
- **Type consistency:** `load_profile`, `read_active_profile`, `write_active_profile`, `PROFILES_DIR`, `ACTIVE_PROFILE_PATH`, `generate_compose(config, profile_name=...)` — all referenced consistently across tasks.
- **No placeholders:** every code step shows complete code; every command shows expected output.

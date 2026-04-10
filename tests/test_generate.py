import pytest
import yaml

def write_yaml(tmp_path, data):
    path = tmp_path / "models.yaml"
    path.write_text(yaml.dump(data, default_flow_style=False))
    return str(path)

class TestLoadConfig:
    def test_loads_valid_config(self, tmp_path):
        from generate import load_config
        data = {
            "global": {"model_base_path": "/mnt/models", "vllm_image": "vllm/vllm-openai:v0.8.5", "gateway_port": 8000, "api_key": ""},
            "models": {"test-model": {"enabled": True, "model_id": "org/model", "model_path": "model-dir", "port": 8001, "gpus": [0], "tensor_parallel": 1, "dtype": "bfloat16", "quantization": "gptq", "max_model_len": 8192, "gpu_memory_utilization": 0.9, "max_num_seqs": 64, "max_num_batched_tokens": 8192, "swap_space": 4, "extra_args": []}},
        }
        config = load_config(write_yaml(tmp_path, data))
        assert config["global"]["gateway_port"] == 8000
        assert "test-model" in config["models"]

    def test_missing_global_raises(self, tmp_path):
        from generate import load_config
        with pytest.raises(SystemExit):
            load_config(write_yaml(tmp_path, {"models": {}}))

    def test_missing_models_raises(self, tmp_path):
        from generate import load_config
        with pytest.raises(SystemExit):
            load_config(write_yaml(tmp_path, {"global": {"model_base_path": "/mnt/models", "vllm_image": "img", "gateway_port": 8000, "api_key": ""}}))

class TestValidation:
    def _base_config(self):
        return {"global": {"model_base_path": "/tmp/models", "vllm_image": "vllm/vllm-openai:v0.8.5", "gateway_port": 8000, "api_key": ""}, "models": {}}

    def _model(self, **overrides):
        base = {"enabled": True, "model_id": "org/model", "model_path": "model-dir", "port": 8001, "gpus": [0], "tensor_parallel": 1, "dtype": "bfloat16", "quantization": "gptq", "max_model_len": 8192, "gpu_memory_utilization": 0.9, "max_num_seqs": 64, "max_num_batched_tokens": 8192, "swap_space": 4, "extra_args": []}
        base.update(overrides)
        return base

    def test_gpu_conflict_raises(self, tmp_path):
        from generate import validate_config
        config = self._base_config()
        config["models"]["a"] = self._model(port=8001, gpus=[0, 1])
        config["models"]["b"] = self._model(port=8002, gpus=[1, 2])
        with pytest.raises(SystemExit):
            validate_config(config)

    def test_port_conflict_raises(self, tmp_path):
        from generate import validate_config
        config = self._base_config()
        config["models"]["a"] = self._model(port=8001, gpus=[0])
        config["models"]["b"] = self._model(port=8001, gpus=[1])
        with pytest.raises(SystemExit):
            validate_config(config)

    def test_no_conflict_passes(self, tmp_path):
        from generate import validate_config
        config = self._base_config()
        config["models"]["a"] = self._model(port=8001, gpus=[0])
        config["models"]["b"] = self._model(port=8002, gpus=[1])
        validate_config(config)

    def test_disabled_model_skipped(self, tmp_path):
        from generate import validate_config
        config = self._base_config()
        config["models"]["a"] = self._model(port=8001, gpus=[0])
        config["models"]["b"] = self._model(port=8001, gpus=[0], enabled=False)
        validate_config(config)

class TestGenerateCompose:
    def _base_config(self):
        return {"global": {"model_base_path": "/mnt/models", "vllm_image": "vllm/vllm-openai:v0.8.5", "gateway_port": 8000, "api_key": ""}, "models": {"test-model": {"enabled": True, "model_id": "org/model", "model_path": "model-dir", "port": 8001, "gpus": [0, 1], "tensor_parallel": 2, "dtype": "bfloat16", "quantization": "gptq", "max_model_len": 8192, "gpu_memory_utilization": 0.92, "max_num_seqs": 64, "max_num_batched_tokens": 8192, "swap_space": 4, "extra_args": ["--trust-remote-code"]}}}

    def test_generates_valid_yaml(self):
        from generate import generate_compose
        parsed = yaml.safe_load(generate_compose(self._base_config()))
        assert "services" in parsed

    def test_vllm_service_has_correct_image(self):
        from generate import generate_compose
        parsed = yaml.safe_load(generate_compose(self._base_config()))
        assert parsed["services"]["test-model"]["image"] == "vllm/vllm-openai:v0.8.5"

    def test_vllm_service_has_gpu_reservation(self):
        from generate import generate_compose
        parsed = yaml.safe_load(generate_compose(self._base_config()))
        devices = parsed["services"]["test-model"]["deploy"]["resources"]["reservations"]["devices"]
        assert devices[0]["device_ids"] == ["0", "1"]
        assert "gpu" in devices[0]["capabilities"]

    def test_vllm_service_has_correct_port(self):
        from generate import generate_compose
        parsed = yaml.safe_load(generate_compose(self._base_config()))
        assert "8001:8000" in parsed["services"]["test-model"]["ports"]

    def test_vllm_command_contains_model_path(self):
        from generate import generate_compose
        parsed = yaml.safe_load(generate_compose(self._base_config()))
        command = parsed["services"]["test-model"]["command"]
        assert "--model" in command
        assert "/models/model-dir" in command

    def test_vllm_command_contains_tensor_parallel(self):
        from generate import generate_compose
        parsed = yaml.safe_load(generate_compose(self._base_config()))
        command = parsed["services"]["test-model"]["command"]
        idx = command.index("--tensor-parallel-size")
        assert command[idx + 1] == "2"

    def test_gateway_service_exists(self):
        from generate import generate_compose
        parsed = yaml.safe_load(generate_compose(self._base_config()))
        assert "gateway" in parsed["services"]
        assert "8000:8000" in parsed["services"]["gateway"]["ports"]

    def test_gateway_depends_on_models(self):
        from generate import generate_compose
        parsed = yaml.safe_load(generate_compose(self._base_config()))
        assert "test-model" in parsed["services"]["gateway"]["depends_on"]

    def test_vllm_has_restart_policy(self):
        from generate import generate_compose
        parsed = yaml.safe_load(generate_compose(self._base_config()))
        assert parsed["services"]["test-model"]["restart"] == "unless-stopped"

    def test_vllm_has_log_rotation(self):
        from generate import generate_compose
        parsed = yaml.safe_load(generate_compose(self._base_config()))
        assert parsed["services"]["test-model"]["logging"]["options"]["max-size"] == "100m"

    def test_vllm_has_healthcheck(self):
        from generate import generate_compose
        parsed = yaml.safe_load(generate_compose(self._base_config()))
        hc = parsed["services"]["test-model"]["healthcheck"]
        assert "localhost:8000/health" in hc["test"]

    def test_disabled_model_excluded(self):
        from generate import generate_compose
        config = self._base_config()
        config["models"]["disabled-model"] = {**config["models"]["test-model"], "enabled": False, "port": 8002, "gpus": [2]}
        parsed = yaml.safe_load(generate_compose(config))
        assert "disabled-model" not in parsed["services"]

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

class TestMain:
    def test_writes_compose_file(self, tmp_path):
        from generate import load_config, validate_config, generate_compose
        config_data = {"global": {"model_base_path": "/mnt/models", "vllm_image": "vllm/vllm-openai:v0.8.5", "gateway_port": 8000, "api_key": ""}, "models": {"test-model": {"enabled": True, "model_id": "org/model", "model_path": "model-dir", "port": 8001, "gpus": [0], "tensor_parallel": 1, "dtype": "bfloat16", "quantization": "gptq", "max_model_len": 8192, "gpu_memory_utilization": 0.9, "max_num_seqs": 64, "max_num_batched_tokens": 8192, "swap_space": 4, "extra_args": []}}}
        config_path = write_yaml(tmp_path, config_data)
        output_path = tmp_path / "docker-compose.yml"
        config = load_config(config_path)
        validate_config(config)
        content = generate_compose(config)
        output_path.write_text(content)
        assert output_path.exists()
        parsed = yaml.safe_load(output_path.read_text())
        assert "test-model" in parsed["services"]
        assert "gateway" in parsed["services"]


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

import pytest

from argus.config import Config, apply_env, load_config


def test_env_overrides_fields():
    cfg = Config()
    apply_env(cfg, {
        "ARGUS_URL": "http://box:9000",
        "ARGUS_PROFILE": "pentest",
        "ARGUS_EFFORT": "high",
        "ARGUS_SOFT_LIMIT": "12000",
        "ARGUS_HOME": "~/pentests/.argus",
    })
    assert cfg.server_url == "http://box:9000"
    assert cfg.profile == "pentest"
    assert cfg.reasoning_effort == "high"
    assert cfg.soft_limit == 12000 and isinstance(cfg.soft_limit, int)
    assert str(cfg.home_dir).endswith("pentests/.argus")


def test_env_ignores_blank_and_bad_int():
    cfg = Config()
    apply_env(cfg, {"ARGUS_URL": "", "ARGUS_PROFILE": None and ""})  # blank: no change
    assert cfg.server_url == Config().server_url
    with pytest.raises(ValueError, match="must be an integer"):
        apply_env(cfg, {"ARGUS_HARD_LIMIT": "lots"})


def test_load_config_validates_env(monkeypatch, tmp_path):
    monkeypatch.setenv("ARGUS_PROFILE", "bogus")
    with pytest.raises(ValueError, match="profile must be one of"):
        load_config(tmp_path / "none.toml")
    monkeypatch.setenv("ARGUS_PROFILE", "pentest")
    monkeypatch.setenv("ARGUS_URL", "http://h:1")
    cfg = load_config(tmp_path / "none.toml")
    assert cfg.profile == "pentest" and cfg.server_url == "http://h:1"


def test_backend_env_and_validation(monkeypatch, tmp_path):
    monkeypatch.setenv("ARGUS_BACKEND", "openai")
    monkeypatch.setenv("ARGUS_MODEL", "gpt-4o")
    monkeypatch.setenv("ARGUS_API_BASE", "http://localhost:11434/v1")
    cfg = load_config(tmp_path / "none.toml")
    assert cfg.backend == "openai" and cfg.model == "gpt-4o"
    assert cfg.api_base == "http://localhost:11434/v1"

    monkeypatch.setenv("ARGUS_BACKEND", "bogus")
    with pytest.raises(ValueError, match="backend must be one of"):
        load_config(tmp_path / "none.toml")


def test_backend_fields_from_toml(tmp_path):
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('backend = "anthropic"\nmodel = "claude-x"\napi_key = "sk-ant"\n'
                        'context_window = 200000\n')
    cfg = load_config(cfg_file)
    assert cfg.backend == "anthropic" and cfg.model == "claude-x"
    assert cfg.api_key == "sk-ant" and cfg.context_window == 200000

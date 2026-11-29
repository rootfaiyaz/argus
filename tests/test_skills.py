from pathlib import Path

from argus.skills import SkillLibrary


def test_bundled_access_control_skill_is_discoverable():
    bundled = Path(__file__).resolve().parent.parent / "argus" / "skills"
    lib = SkillLibrary([bundled])
    skill = lib.get("access-control-testing")
    assert skill is not None
    body = skill.body()
    assert "horizontal" in body.lower()
    assert "track" in body and "finding" in body


def test_shared_skill_dirs_follow_symlinks_and_skip_hidden(tmp_path):
    real = tmp_path / "installed" / "browser"
    real.mkdir(parents=True)
    (real / "SKILL.md").write_text("---\nname: browser\ndescription: Drive a browser\n---\nRun `browser skill`.\n")
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "browser").symlink_to(real)
    (shared / ".trash" / "old").mkdir(parents=True)
    (shared / ".trash" / "old" / "SKILL.md").write_text("---\nname: old\n---\n")
    lib = SkillLibrary([tmp_path / "project", shared])
    assert lib.names() == ["browser"]
    assert lib.get("browser").path.parent == shared / "browser"

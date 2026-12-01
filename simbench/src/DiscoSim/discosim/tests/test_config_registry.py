"""Sensor knowledge base and config files."""
import copy, json, tempfile
from pathlib import Path
from discosim import CONFIGS
from discosim.core import registry
from discosim.core.config import SimConfig, BGT60_PROFILES, BGT60_SDK_REFERENCE, RadarConfig


def test_registry_specs_consistent():
    bad = registry.check(); assert not bad, bad
    return f"{len(registry.ids())} sensors ({', '.join(registry.ids())})"


def test_registry_is_source_of_bgt_presets():
    # every SDK preset comes from the registry unchanged; extra presets (configs/sensors/*.json) are added on top
    assert all(BGT60_PROFILES[k] == v for k, v in BGT60_SDK_REFERENCE.items()), (BGT60_PROFILES, BGT60_SDK_REFERENCE)
    extra = sorted(set(BGT60_PROFILES) - set(BGT60_SDK_REFERENCE))
    r = registry.make("bgt60tr13c_safe", name="x")
    assert abs(r.range_res_m - 0.15) < 1e-3 and abs(r.max_range_m - 4.8) < 1e-2 and abs(r.v_max_m_s - 2.45) < 1e-2
    return r.summary() + f" | extra presets from configs/sensors: {extra}"


def test_user_sensor_dir_and_search():
    assert "bgt60tr13c_example_5hz" in registry.ids("radar")
    assert registry.make("bgt60tr13c_example_5hz").frame_rate_hz == 5.0
    hits = [s["id"] for s in registry.search("infineon 60 ghz", "radar")]
    assert "bgt60tr13c_safe" in hits
    return f"search 'infineon 60 ghz' -> {hits}"


def test_yaml_registry_form_equals_defaults():
    cfg = SimConfig.load(CONFIGS / "lab_room.yaml"); ref = SimConfig()
    assert [r.to_dict() for r in cfg.radars] == [r.to_dict() for r in ref.radars]
    assert cfg.camera == ref.camera and cfg.depth == ref.depth and cfg.thermal == ref.thermal
    assert len(cfg.scenario["steps"]) == 3 and cfg.model_config == "configs/model_config.yaml"
    return "lab_room.yaml == built-in defaults (+ scenario, gui)"


def test_save_load_roundtrip_yaml_json():
    cfg = SimConfig.load(CONFIGS / "lab_room.yaml"); cfg.radars[1].position = [1.0, -1.0, 1.2]
    with tempfile.TemporaryDirectory() as d:
        for ext in (".yaml", ".json"):
            p = Path(d) / f"c{ext}"; cfg.save(p); back = SimConfig.load(p)
            assert back.to_dict() == cfg.to_dict(), ext
    return "explicit YAML + JSON round trip"


def test_old_json_example_still_loads():
    c = SimConfig.load(CONFIGS / "examples" / "default_bgt60_safe.json")
    assert c.radars[0].model == "BGT60TR13C"
    return f"{len(c.radars)} radars"

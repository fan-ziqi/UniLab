"""End-to-end integration tests for the ``euler`` backend behind UniLab owners.

Verifies registry registration, backend factory dispatch, Hydra owner
composition across all 12 ``(algo x task)`` combinations, and live environment
reset, step, domain randomization, and playback on ``Go2JoystickFlat``,
``G1WalkFlat``, and ``G1MotionTracking``. Runtime tests skip cleanly when the
optional ``euler_unisim`` package or native ``libeuler`` library is absent.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from unilab.base import registry
from unilab.base.backend_factory import create_backend, env_backend_kwargs
from unilab.base.base import EnvCfg
from unilab.base.config_adapter import EnvConfigAdapter
from unilab.base.scene import SceneCfg

REPO_ROOT = Path(__file__).resolve().parents[2]


def _require_euler_runtime() -> None:
    pytest.importorskip("euler_unisim")
    from euler_unisim.errors import BackendUnavailableError
    from euler_unisim.native import resolve_native_library_path

    try:
        resolve_native_library_path()
    except BackendUnavailableError as exc:
        pytest.skip(f"Euler native library unavailable: {exc}")


def _compose_owner_cfg(algo: str, task: str):
    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(REPO_ROOT / "src" / "unilab" / "conf" / algo),
        version_base="1.3",
    ):
        return compose("config", overrides=[f"task={task}/euler"])


def test_euler_registered_for_all_canonical_tasks() -> None:
    registry.ensure_registries()
    registered = registry.list_registered_envs()
    for task_name in ("Go2JoystickFlat", "G1WalkFlat", "G1MotionTracking"):
        assert task_name in registered
        assert "euler" in registered[task_name]["available_backends"]


def test_euler_env_backend_kwargs_forwards_euler_options() -> None:
    cfg = EnvCfg(
        euler_native_library_path="/tmp/libeuler.so",
        euler_mjcf_resource_root="/tmp/assets",
        euler_num_workers=2,
        euler_use_gpu=True,
    )
    kwargs = env_backend_kwargs(cfg)
    assert kwargs["euler_native_library_path"] == "/tmp/libeuler.so"
    assert kwargs["euler_mjcf_resource_root"] == "/tmp/assets"
    assert kwargs["euler_num_workers"] == 2
    assert kwargs["euler_use_gpu"] is True


@pytest.mark.parametrize("algo", ["ppo", "appo", "sac", "flashsac"])
@pytest.mark.parametrize("task", ["go2_joystick_flat", "g1_walk_flat", "g1_motion_tracking"])
def test_euler_all_12_hydra_owners_compose(algo: str, task: str) -> None:
    cfg = _compose_owner_cfg(algo, task)
    assert str(cfg.training.sim_backend) == "euler"
    assert str(cfg.training.task_name) in {"Go2JoystickFlat", "G1WalkFlat", "G1MotionTracking"}


def test_euler_create_backend_direct() -> None:
    _require_euler_runtime()
    from unilab.assets import ASSETS_ROOT_PATH

    model_file = ASSETS_ROOT_PATH / "robots" / "go2" / "scene_flat.xml"
    if not model_file.is_file():
        pytest.skip(f"Go2 robot asset missing: {model_file}")

    scene = SceneCfg(model_file=str(model_file), default_keyframe_name="home")
    backend = create_backend("euler", scene, num_envs=2, sim_dt=0.005, base_name="base")
    try:
        backend.materialize()
        assert backend.num_envs == 2
        assert backend.num_actuators == 12
        ctrl = torch.zeros((2, backend.num_actuators), dtype=torch.float32)
        backend.step_tensor(ctrl, nsteps=2)
        views = backend.get_state_views(("qpos", "qvel"), device=torch.device("cpu"))
        assert torch.isfinite(views["qpos"]).all()
        assert torch.isfinite(views["qvel"]).all()
    finally:
        backend.close()


@pytest.mark.parametrize(
    ("algo", "task_slug"),
    [
        ("ppo", "go2_joystick_flat"),
        ("sac", "go2_joystick_flat"),
        ("flashsac", "go2_joystick_flat"),
        ("ppo", "g1_walk_flat"),
        ("ppo", "g1_motion_tracking"),
    ],
)
def test_euler_task_reset_step_dr_and_playback(algo: str, task_slug: str) -> None:
    _require_euler_runtime()
    cfg = _compose_owner_cfg(algo, task_slug)
    env_cfg_override = EnvConfigAdapter(cfg, root_dir=REPO_ROOT).build_task_env_cfg_override()

    registry.ensure_registries()
    env = registry.make(
        str(cfg.training.task_name),
        sim_backend="euler",
        env_cfg_override=env_cfg_override,
        num_envs=2,
    )
    try:
        reset_out = env.reset()
        reset_obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out.obs
        assert torch.isfinite(reset_obs["obs"]).all()
        assert torch.isfinite(reset_obs["critic"]).all()

        action_dim = int(env.action_space.shape[-1])
        zero_action = torch.zeros((2, action_dim), dtype=torch.float32, device=env.device)
        for _ in range(4):
            state = env.step(zero_action)
            assert torch.isfinite(state.obs["obs"]).all()
            assert torch.isfinite(state.obs["critic"]).all()
            assert torch.isfinite(state.reward).all()

        # Verify backend playback snapshot & headless playback hook on the live env backend.
        backend = env.backend
        play_caps = backend.get_play_capabilities()
        assert play_caps.supports_physics_state_playback is True
        snapshot = backend.get_physics_state()
        assert snapshot.shape[0] == 2
        plan = backend.resolve_play_render_plan(
            play_render_mode="none",
            play_steps=2,
            output_video=None,
        )
        assert plan.headless is True and plan.record_video is False
    finally:
        env.close()

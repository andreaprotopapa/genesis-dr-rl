import math
import os
from dataclasses import dataclass

import numpy as np
import quadrants as qd
import torch
import genesis as gs


# Young's modulus E of the worm muscle material and its search/DR bounds.
# "default": material of the original Genesis worm example, used for the paper's experiments
#            and for the included target trajectory.
# "soft": a softer material, E = 5000 with bounds [2000, 7000].
WORM_MATERIAL_PRESETS = {
    "default": {"material_E": 5e5, "dr_E_min_search": 2e5, "dr_E_max_search": 7e5},
    "soft": {"material_E": 5000.0, "dr_E_min_search": 2000.0, "dr_E_max_search": 7000.0},
}


@dataclass
class WormEnvCfg:
    num_envs: int
    episode_length_s: float
    num_actions: int
    num_obs: int


@qd.data_oriented
class PerEnvMuscle(gs.materials.MPM.Muscle):
    """Neo-Hookean MPM muscle with its own E/nu in every environment.

    The stock material derives mu, lam and stiffness from E/nu once, in its
    constructor, and Genesis compiles them into the stress kernel as constants.
    Here the kernel reads them from per-env fields, which can change at any time.

    Genesis does not tell a material which env it is computing. The particle state
    `Jp` is stored per env and passed to the stress function, but only the Snow
    material uses it, so here it holds the env index. `bind_env_index` must be
    called once after the scene is built; resets then preserve it.
    """

    def __init__(self, E, nu, rho, n_groups, n_envs):
        super().__init__(E=E, nu=nu, rho=rho, model="neohooken", n_groups=n_groups)
        self._n_envs = n_envs
        self._mu_field = qd.field(dtype=gs.qd_float, shape=(n_envs,))
        self._lam_field = qd.field(dtype=gs.qd_float, shape=(n_envs,))
        self._stiffness_field = qd.field(dtype=gs.qd_float, shape=(n_envs,))
        self._env_E = torch.full((n_envs,), float(E), dtype=torch.float64, device="cpu")
        self._env_nu = torch.full((n_envs,), float(nu), dtype=torch.float64, device="cpu")
        self.set_elastic_params(self._env_E, self._env_nu)

    def __eq__(self, other):
        return self is other

    __hash__ = object.__hash__

    def bind_env_index(self, scene):
        """Store the env index in `Jp`, in both the live and the initial state."""
        solver = scene.sim.mpm_solver
        if solver.n_particles != sum(e.n_particles for e in solver.entities if e.material is self):
            raise RuntimeError("PerEnvMuscle must be the only MPM material in the scene.")
        index = torch.arange(self._n_envs, dtype=gs.tc_float, device=gs.device)
        initial = next(
            state
            for state, sim_solver in zip(scene._init_state, scene.sim.solvers)
            if sim_solver is solver
        )
        initial.Jp.copy_(index[:, None].expand(-1, solver.n_particles))
        solver.set_state(scene.sim.cur_substep_local, initial)
        self.check_env_index(scene)

    def check_env_index(self, scene):
        solver = scene.sim.mpm_solver
        Jp = solver.get_state(scene.sim.cur_substep_local).Jp
        index = torch.arange(self._n_envs, dtype=Jp.dtype, device=Jp.device)
        if not bool((Jp == index[:, None]).all()):
            raise RuntimeError("Env index stored in the MPM particle state was overwritten.")

    def set_elastic_params(self, E, nu, env_ids=None):
        """Set E/nu (scalars or one value per env in `env_ids`; default all envs)."""
        ids = slice(None) if env_ids is None else torch.as_tensor(env_ids, dtype=torch.long, device="cpu")
        env_E, env_nu = self._env_E.clone(), self._env_nu.clone()
        env_E[ids] = torch.as_tensor(E, dtype=torch.float64, device="cpu")
        env_nu[ids] = torch.as_tensor(nu, dtype=torch.float64, device="cpu")
        if not bool((torch.isfinite(env_E) & (env_E > 0.0)).all()):
            raise ValueError(f"Young's modulus must be finite and > 0, got {env_E.tolist()}.")
        if not bool(((env_nu >= 0.0) & (env_nu < 0.5)).all()):
            raise ValueError(f"Poisson ratio must be in [0, 0.5), got {env_nu.tolist()}.")
        self._env_E, self._env_nu = env_E, env_nu
        for field, value in (
            (self._mu_field, self.mu),
            (self._lam_field, self.lam),
            (self._stiffness_field, self.stiffness),
        ):
            field.from_numpy(value.to(gs.tc_float).numpy())

    # One value per env, on CPU.
    @property
    def E(self):
        return self._env_E.clone()

    @property
    def nu(self):
        return self._env_nu.clone()

    @property
    def mu(self):
        return self._env_E / (2.0 * (1.0 + self._env_nu))

    @property
    def lam(self):
        return self._env_E * self._env_nu / ((1.0 + self._env_nu) * (1.0 - 2.0 * self._env_nu))

    @property
    def stiffness(self):
        return self._env_E.clone()  # Genesis uses Young's modulus as muscle stiffness.

    # The two methods below mirror Genesis 0.4.1 (Elastic / Muscle), reading fields.
    @qd.func
    def update_stress_neohooken(self, U, S, V, F_tmp, F_new, J, Jp, actu, m_dir):
        i_b = qd.cast(Jp + 0.5, gs.qd_int)
        mu = self._mu_field[i_b]
        lam = self._lam_field[i_b]
        return mu * (F_tmp @ F_tmp.transpose()) + qd.Matrix.identity(gs.qd_float, 3) * (
            lam * qd.log(J) - mu
        )

    @qd.func
    def _update_stress_with_actuation(self, U, S, V, F_tmp, F_new, J, Jp, actu, m_dir):
        stress = self._update_stress_without_actuation(
            U, S, V, F_tmp, F_new, J, Jp, actu, m_dir
        )
        i_b = qd.cast(Jp + 0.5, gs.qd_int)
        AAt = m_dir.outer_product(m_dir)
        stress += self._stiffness_field[i_b] * actu * F_tmp @ AAt @ F_tmp.transpose()
        return stress


class WormEnv:
    def __init__(
        self,
        num_envs=256,
        episode_length_s=10.0,
        episode_length_steps=None,
        dt_control=0.02,
        mpm_dt=2e-4,
        substeps=20,
        action_repeat=None,
        show_viewer=False,
        mesh_path=None,
        add_camera_for_recording=False,
        reward_mode="mixed",
        w_forward=5.0,
        w_forward_vel=0.25,
        w_forward_step=2.0,
        w_vert=5.0,
        w_height=5.0,
        w_lateral=0.2,
        w_ctrl=0.001,
        w_smooth=0.1,
        w_idle=0.0,
        w_wave=0.5,
        w_terminal_progress=0.0,
        use_gait_params=False,
        gait_actuation_mode="wave4",
        reference_line_y=None,
        num_obs_override=None,
        idle_threshold=0.10,
        material_E=5e5,
        material_nu=0.45,
        material_rho=10000.0,
        dr_E_min_search=2e5,
        dr_E_max_search=7e5,
        dr_nu_min_search=0.4,
        dr_nu_max_search=0.4999,
        dr_application_mode="strict_per_env",
        clamp_actuation=False,
        gait_omega=0.08,
        single3_offset=0.5,
        single3_amp_min=0.6,
        single3_amp_max=1.2,
        wave_amp_min=0.10,
        wave_amp_max=0.50,
        onehot_amp_min=0.10,
        onehot_amp_max=0.50,
        w_upward_vel=2.0,
        w_air=6.0,
        timeout_terminal_bonus_only=True,
    ):
        self.num_envs = num_envs
        self.device = gs.device
        self.use_gait_params = use_gait_params
        self.gait_actuation_mode = gait_actuation_mode

        valid_gait_modes = {"wave4", "single3", "onehot4"}
        if self.gait_actuation_mode not in valid_gait_modes:
            raise ValueError(
                f"Invalid gait_actuation_mode='{self.gait_actuation_mode}'. "
                f"Expected one of {sorted(valid_gait_modes)}."
            )
        if self.use_gait_params:
            print(
                f"[WormEnv] Gait action mode enabled: gait_actuation_mode='{self.gait_actuation_mode}'"
            )

        # Forward is NEGATIVE Y for this worm.
        self.forward_axis = 1
        self.forward_sign = -1.0
        self.lateral_axis = 0

        # Direct action mode: 4 muscle groups.
        # Gait mode: 2 policy outputs = [amplitude_like, phase_like].
        self.num_actions = 2 if use_gait_params else 4

        # Obs size: default 9; override for checkpoint compatibility (e.g. 11 = v0 gait format)
        if num_obs_override is not None:
            self.num_obs = num_obs_override
        else:
            self.num_obs = 9

        # prev_action in obs: 4 when num_obs=11 (v0 gait format), else num_actions
        self._prev_action_obs_size = (
            4 if (self.num_obs == 11 and use_gait_params) else self.num_actions
        )

        self.reward_mode = reward_mode
        self.w_forward = w_forward
        self.w_forward_step = w_forward_step
        self.w_forward_vel = w_forward_vel
        self.w_vert = w_vert
        self.w_height = w_height
        self.w_lateral = w_lateral
        self.w_ctrl = w_ctrl
        self.w_smooth = w_smooth
        self.w_idle = w_idle
        self.idle_threshold = idle_threshold
        self.w_wave = w_wave
        self.w_terminal_progress = w_terminal_progress
        self.w_upward_vel = w_upward_vel
        self.w_air = w_air
        self.timeout_terminal_bonus_only = timeout_terminal_bonus_only

        if dr_E_min_search >= dr_E_max_search:
            raise ValueError(
                "Invalid E search space: "
                f"min ({dr_E_min_search}) must be < max ({dr_E_max_search})."
            )
        if dr_nu_min_search >= dr_nu_max_search:
            raise ValueError(
                "Invalid nu search space: "
                f"min ({dr_nu_min_search}) must be < max ({dr_nu_max_search})."
            )

        self.material_E = float(material_E)
        self.material_nu = float(material_nu)
        self.material_rho = float(material_rho)
        self._dr_E_min_search = float(dr_E_min_search)
        self._dr_E_max_search = float(dr_E_max_search)
        self._dr_nu_min_search = float(dr_nu_min_search)
        self._dr_nu_max_search = float(dr_nu_max_search)
        valid_dr_modes = {"strict_per_env", "global_per_reset"}
        if dr_application_mode not in valid_dr_modes:
            raise ValueError(
                f"Invalid dr_application_mode='{dr_application_mode}'. "
                f"Expected one of {sorted(valid_dr_modes)}."
            )
        self.dr_application_mode = dr_application_mode

        self.task_dim = 2
        self.dyn_ind_to_name = {
            0: "YoungModulus",
            1: "PoissonRatio",
        }
        self.min_task = np.zeros(self.task_dim, dtype=np.float64)
        self.max_task = np.zeros(self.task_dim, dtype=np.float64)
        self.mean_task = np.zeros(self.task_dim, dtype=np.float64)
        self.stdev_task = np.zeros(self.task_dim, dtype=np.float64)
        self.sampling = None
        self._npdr_posterior = None
        self.dr_training = False
        # Steps since the shared material was last resampled (see `_shared_dr_active`).
        self._shared_episode_step = 0
        self._current_task = torch.zeros(
            (self.num_envs, self.task_dim), dtype=gs.tc_float, device=self.device
        )
        self._dr_tolerance = 1e-5

        self.clamp_actuation = clamp_actuation
        self.gait_omega = gait_omega
        self.single3_offset = single3_offset
        self.single3_amp_min = single3_amp_min
        self.single3_amp_max = single3_amp_max
        self.wave_amp_min = wave_amp_min
        self.wave_amp_max = wave_amp_max
        self.onehot_amp_min = onehot_amp_min
        self.onehot_amp_max = onehot_amp_max

        self.nominal_height_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=gs.tc_float
        )
        self.spawn_com_buf = torch.zeros(
            self.num_envs, 3, device=self.device, dtype=gs.tc_float
        )

        self.prev_act_buf = torch.zeros(
            self.num_envs, 4, device=self.device, dtype=gs.tc_float
        )

        self.episode_cum_forward = torch.zeros(
            (self.num_envs,), dtype=gs.tc_float, device=self.device
        )
        self.episode_forward_vel = torch.zeros(
            (self.num_envs,), dtype=gs.tc_float, device=self.device
        )
        self.episode_cum_tip_forward = torch.zeros(
            (self.num_envs,), dtype=gs.tc_float, device=self.device
        )

        self.init_com_pos = torch.zeros(
            (self.num_envs, 3), dtype=gs.tc_float, device=self.device
        )
        self.init_tip_y = torch.zeros(
            (self.num_envs,), dtype=gs.tc_float, device=self.device
        )
        self.prev_tip_y = torch.zeros(
            (self.num_envs,), dtype=gs.tc_float, device=self.device
        )

        self.cum_forward_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=gs.tc_float
        )
        self.cum_tip_forward_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=gs.tc_float
        )

        # Store terminal metrics before auto-reset, so evaluation code can read them.
        self.last_terminal_com_pos = torch.zeros(
            (self.num_envs, 3), dtype=gs.tc_float, device=self.device
        )
        self.last_terminal_tip_y = torch.zeros(
            (self.num_envs,), dtype=gs.tc_float, device=self.device
        )
        self.last_terminal_cum_forward = torch.zeros(
            (self.num_envs,), dtype=gs.tc_float, device=self.device
        )
        self.last_terminal_cum_tip_forward = torch.zeros(
            (self.num_envs,), dtype=gs.tc_float, device=self.device
        )
        self.last_done_mask = torch.zeros(
            (self.num_envs,), dtype=torch.bool, device=self.device
        )
        self.last_timeout_mask = torch.zeros(
            (self.num_envs,), dtype=torch.bool, device=self.device
        )

        self.dt_control = dt_control
        self.mpm_dt = mpm_dt
        self.substeps = substeps

        sim_dt = mpm_dt * substeps
        if action_repeat is None:
            self.action_repeat = max(1, int(round(dt_control / sim_dt)))
        else:
            self.action_repeat = action_repeat
        self.dt = sim_dt * self.action_repeat
        if episode_length_steps is not None:
            if episode_length_steps <= 0:
                raise ValueError(
                    f"episode_length_steps must be > 0, got {episode_length_steps}"
                )
            self.max_episode_length = int(episode_length_steps)
        else:
            self.max_episode_length = math.ceil(episode_length_s / self.dt)
        effective_episode_length_s = self.max_episode_length * self.dt

        if mesh_path is None:
            candidates = [
                "meshes/worm/worm.obj",
                "genesis/assets/meshes/worm/worm.obj",
                os.path.join(os.path.dirname(__file__), "meshes/worm/worm.obj"),
                "../../Genesis/genesis/assets/meshes/worm/worm.obj"
            ]
            for candidate in candidates:
                if os.path.exists(candidate):
                    mesh_path = candidate
                    break
            if mesh_path is None:
                raise FileNotFoundError(
                    "Could not find worm mesh. Pass mesh_path explicitly."
                )

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                substeps=substeps,
                gravity=(0, 0, -9.8),
            ),
            rigid_options=gs.options.RigidOptions(
                use_gjk_collision=True,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(1.5, 0, 0.8),
                camera_lookat=(0.0, 0.0, 0.0),
                camera_fov=40,
            ),
            mpm_options=gs.options.MPMOptions(
                dt=mpm_dt,
                lower_bound=(-1.0, -1.0, -0.2),
                upper_bound=(1.0, 1.0, 1.0),
            ),
            vis_options=gs.options.VisOptions(
                render_particle_as="tet",
                show_world_frame=True,
                visualize_mpm_boundary=False,
                particle_size_scale=0.3,
                ambient_light=(0.3, 0.3, 0.3),
                shadow=True,
                plane_reflection=True,
            ),
            renderer=gs.renderers.Rasterizer(),
            show_viewer=show_viewer,
        )

        self.scene.add_entity(
            morph=gs.morphs.Plane(),
            material=gs.materials.Rigid(coup_friction=5.0),
        )

        self.worm = self.scene.add_entity(
            morph=gs.morphs.Mesh(
                file=mesh_path,
                pos=(0.3, 0.3, 0.001),
                scale=0.1,
                euler=(90, 0, 0),
            ),
            material=PerEnvMuscle(
                E=self.material_E,
                nu=self.material_nu,
                rho=self.material_rho,
                n_groups=4,
                n_envs=num_envs,
            ),
            surface=gs.surfaces.Default(color=(0.95, 0.95, 0.95)),
        )

        if reference_line_y is not None:
            self.scene.add_entity(
                morph=gs.morphs.Box(
                    pos=(0.3, reference_line_y, 0.02),
                    size=(0.8, 0.003, 0.003),
                ),
                material=gs.materials.Kinematic(),
                surface=gs.surfaces.Default(color=(1.0, 0.2, 0.2)),
            )

        if add_camera_for_recording:
            self.record_cam = self.scene.add_camera(
                res=(1280, 720),
                pos=(1.2, -0.6, 0.6),
                lookat=(0.3, 0.3, 0.05),
                fov=35,
                GUI=False,
            )
        else:
            self.record_cam = None

        self.scene.build(n_envs=num_envs)
        self.worm.material.bind_env_index(self.scene)
        self._setup_muscle()
        self._set_initial_task_state()

        self.obs_buf = torch.zeros(
            (self.num_envs, self.num_obs), dtype=gs.tc_float, device=self.device
        )
        self.rew_buf = torch.zeros(
            (self.num_envs,), dtype=gs.tc_float, device=self.device
        )
        self.reset_buf = torch.ones(
            (self.num_envs,), dtype=torch.bool, device=self.device
        )
        self.episode_length_buf = torch.zeros(
            (self.num_envs,), dtype=gs.tc_int, device=self.device
        )

        self.prev_com_pos = torch.zeros(
            (self.num_envs, 3), dtype=gs.tc_float, device=self.device
        )
        self.prev_action = torch.zeros(
            (self.num_envs, self._prev_action_obs_size),
            dtype=gs.tc_float,
            device=self.device,
        )

        # Actual 4-group muscle actuation sent to Genesis.
        self.actions = torch.zeros(
            (self.num_envs, 4), dtype=gs.tc_float, device=self.device
        )

        self.phase_buf = torch.zeros(
            (self.num_envs,), dtype=gs.tc_float, device=self.device
        )

        self.extras = {"observations": {}}
        self.cfg = WormEnvCfg(
            num_envs=num_envs,
            episode_length_s=effective_episode_length_s,
            num_actions=self.num_actions,
            num_obs=self.num_obs,
        )

        self.episode_sums = {
            "rew_forward": torch.zeros(
                (self.num_envs,), dtype=gs.tc_float, device=self.device
            ),
            "rew_ctrl": torch.zeros(
                (self.num_envs,), dtype=gs.tc_float, device=self.device
            ),
            "rew_smooth": torch.zeros(
                (self.num_envs,), dtype=gs.tc_float, device=self.device
            ),
            "rew_idle": torch.zeros(
                (self.num_envs,), dtype=gs.tc_float, device=self.device
            ),
            "rew_total": torch.zeros(
                (self.num_envs,), dtype=gs.tc_float, device=self.device
            ),
        }

    def _set_initial_task_state(self):
        self.set_task_search_bounds()
        initial_task = torch.tensor(
            [self.material_E, self.material_nu],
            dtype=gs.tc_float,
            device=self.device,
        ).unsqueeze(0)
        initial_task = initial_task.repeat(self.num_envs, 1)
        self._current_task.copy_(initial_task)

    def _validate_task_shape(self, task):
        if task.ndim != 2 or task.shape[1] != self.task_dim:
            raise ValueError(
                f"Task must have shape (N, {self.task_dim}), got {tuple(task.shape)}."
            )

    def _normalize_env_ids(self, env_ids):
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        if env_ids.dtype == torch.bool:
            ids = torch.where(env_ids)[0]
        else:
            ids = env_ids.to(dtype=torch.long, device=self.device)
        if ids.numel() == 0:
            return ids
        if torch.any(ids < 0) or torch.any(ids >= self.num_envs):
            raise ValueError(
                f"env_ids out of range [0, {self.num_envs - 1}]: {ids.tolist()}"
            )
        return ids

    def _reset_scene(self, env_ids=None):
        """Reset the simulation of `env_ids` only (default: all envs).

        The MPM solver in Genesis 0.4.1 ignores `envs_idx` and puts every env back
        to its initial state, so the other envs are restored afterwards.
        """
        if env_ids is None or len(env_ids) == self.num_envs:
            self.scene.reset()
            return

        solver = self.scene.sim.mpm_solver
        before = solver.get_state(self.scene.sim.cur_substep_local)
        self.scene.reset(envs_idx=env_ids)
        frame = self.scene.sim.cur_substep_local
        merged = solver.get_state(frame)
        keep = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        keep[env_ids] = False
        for name in ("pos", "vel", "C", "F", "Jp", "active"):
            getattr(merged, name)[keep] = getattr(before, name)[keep]
        solver.set_state(frame, merged)

    def _apply_task_to_material(self, task, env_ids=None):
        env_ids = self._normalize_env_ids(env_ids)
        if env_ids.numel() == 0:
            return

        self._validate_task_shape(task)
        if task.shape[0] != env_ids.shape[0]:
            raise ValueError(
                "Task rows must match env_ids length. "
                f"Got task rows={task.shape[0]}, env_ids={env_ids.shape[0]}."
            )

        mat = self.worm.material
        mat.check_env_index(self.scene)
        if self.dr_application_mode == "global_per_reset":
            if not torch.allclose(
                task, task[0:1].expand_as(task), atol=self._dr_tolerance, rtol=0.0
            ):
                raise ValueError(
                    "global_per_reset mode received multiple different task rows. "
                    "All rows must be identical when using global material updates. "
                    f"Got task shape {tuple(task.shape)}."
                )
            mat.set_elastic_params(task[0, 0], task[0, 1])
            self._current_task[:] = task[0]
        else:
            mat.set_elastic_params(task[:, 0], task[:, 1], env_ids=env_ids)

    def get_search_bounds(self, index):
        if index == 0:
            return self._dr_E_min_search, self._dr_E_max_search
        if index == 1:
            return self._dr_nu_min_search, self._dr_nu_max_search
        raise IndexError(f"Invalid task index {index}; expected 0 or 1.")

    def set_task_search_bounds(self):
        for i in range(self.task_dim):
            b = self.get_search_bounds(i)
            self.min_task[i], self.max_task[i] = b[0], b[1]
            # Keep truncnorm defaults aligned with search space.
            self.mean_task[i] = 0.5 * (b[0] + b[1])
            self.stdev_task[i] = 0.25 * (b[1] - b[0])

    def get_task_search_bounds(self):
        return self.min_task.copy(), self.max_task.copy()

    def get_task_lower_bound(self, index):
        smin, _ = self.get_search_bounds(index)
        return float(smin)

    def get_task_upper_bound(self, index):
        _, smax = self.get_search_bounds(index)
        return float(smax)

    def set_dr_training(self, flag):
        self.dr_training = bool(flag)

    @property
    def _shared_dr_active(self):
        """Whether all envs share one randomized material, and so one episode clock.

        The batch times out together and only then resamples the material. An env
        that terminates early restarts at once with the current material, and its
        new episode is cut short by the next batch timeout.
        """
        return self.dr_training and self.dr_application_mode == "global_per_reset"

    def get_dr_training(self):
        return self.dr_training

    def set_udr_distribution(self, bounds):
        bounds = np.asarray(bounds, dtype=np.float64)
        if bounds.shape != (self.task_dim * 2,):
            raise ValueError(
                f"UDR bounds must have shape ({self.task_dim * 2},), got {bounds.shape}."
            )

        for i in range(self.task_dim):
            bmin = float(bounds[i * 2])
            bmax = float(bounds[i * 2 + 1])
            smin, smax = self.get_search_bounds(i)
            if bmin >= bmax:
                raise ValueError(
                    f"Invalid UDR bounds for {self.dyn_ind_to_name[i]}: "
                    f"min ({bmin}) must be < max ({bmax})."
                )
            if bmin < smin or bmax > smax:
                raise ValueError(
                    f"UDR bounds for {self.dyn_ind_to_name[i]} out of search space: "
                    f"[{bmin}, {bmax}] not within [{smin}, {smax}]."
                )
            self.min_task[i] = bmin
            self.max_task[i] = bmax
            # Keep truncnorm params internally consistent after switching mode.
            self.mean_task[i] = 0.5 * (bmin + bmax)
            self.stdev_task[i] = max(1e-12, 0.25 * (bmax - bmin))
        self.sampling = "uniform"
        self._npdr_posterior = None

    def set_truncnorm_distribution(self, bounds):
        bounds = np.asarray(bounds, dtype=np.float64)
        if bounds.shape != (self.task_dim * 2,):
            raise ValueError(
                f"Truncnorm bounds must have shape ({self.task_dim * 2},), got {bounds.shape}."
            )

        for i in range(self.task_dim):
            mean = float(bounds[i * 2])
            stdev = float(bounds[i * 2 + 1])
            if stdev <= 0.0 or not np.isfinite(stdev):
                raise ValueError(
                    f"Invalid truncnorm stdev for {self.dyn_ind_to_name[i]}: {stdev}. "
                    "Expected a finite value > 0."
                )
            smin, smax = self.get_search_bounds(i)
            if mean < smin or mean > smax:
                # Allow out-of-interval Gaussian mean; sampling is truncated by rejection
                # in `sample_task()` via `[low, high]` checks.
                if not hasattr(self, "_truncnorm_mean_out_of_bounds_reported"):
                    self._truncnorm_mean_out_of_bounds_reported = True
                    print(
                        "[WormEnv][DR] Warning: truncnorm mean outside search bounds for "
                        f"{self.dyn_ind_to_name[i]} (mean={mean}, bounds=[{smin}, {smax}]). "
                        "Sampling will be truncated via rejection sampling."
                    )
            self.mean_task[i] = mean
            self.stdev_task[i] = stdev
        self.sampling = "truncnorm"
        self._npdr_posterior = None

    def set_npdr_distribution(self, posterior):
        if posterior is None:
            raise ValueError("NPDR posterior cannot be None.")
        if not hasattr(posterior, "sample"):
            raise TypeError(
                "NPDR posterior must expose a callable 'sample(sample_shape, ...)' method."
            )
        self._npdr_posterior = posterior
        self.sampling = "npdr"

    def set_dr_distribution(self, dr_type, distr):
        if dr_type == "uniform":
            self.set_udr_distribution(distr)
            return
        if dr_type == "truncnorm":
            self.set_truncnorm_distribution(distr)
            return
        # NPDR in this codebase is essentially "sample from an arbitrary posterior"
        # object that exposes `sample()`. BayesSim MoG posteriors fit the same
        # interface, so we also provide a clearer alias `dr_type='MoG'`.
        if dr_type in ("NPDR", "MoG"):
            self.set_npdr_distribution(distr)
            return
        raise ValueError(
            f"Unsupported dr_type '{dr_type}'. "
            "Supported types: 'uniform', 'truncnorm', 'NPDR', 'MoG'."
        )

    def sample_task(self, env_ids=None):
        if self.sampling not in ("uniform", "truncnorm", "npdr"):
            raise ValueError(
                "Sampling strategy is not set. "
                "Call set_dr_distribution(dr_type, bounds) before sampling."
            )
        env_ids = self._normalize_env_ids(env_ids)
        n = int(env_ids.shape[0])
        if n == 0:
            return torch.zeros((0, self.task_dim), dtype=gs.tc_float, device=self.device)

        if self.sampling == "uniform":
            low = torch.tensor(self.min_task, dtype=gs.tc_float, device=self.device)
            high = torch.tensor(self.max_task, dtype=gs.tc_float, device=self.device)
            rand01 = torch.rand((n, self.task_dim), dtype=gs.tc_float, device=self.device)
            return low.unsqueeze(0) + (high - low).unsqueeze(0) * rand01

        if self.sampling == "npdr":
            if self._npdr_posterior is None:
                raise RuntimeError(
                    "NPDR sampling selected but posterior is missing. "
                    "Call set_dr_distribution('NPDR', posterior) first."
                )
            try:
                sampled = self._npdr_posterior.sample((n,))
            except TypeError as e:
                raise RuntimeError(
                    "NPDR posterior.sample failed. Ensure the posterior has default conditioning "
                    "set during inference (e.g. posterior.set_default_x(x_o))."
                ) from e
            except Exception as e:
                raise RuntimeError(
                    f"NPDR posterior.sample failed with error: {e!r}"
                ) from e

            sampled = torch.as_tensor(sampled, dtype=gs.tc_float, device=self.device)
            if sampled.ndim > 2:
                sampled = sampled.reshape(sampled.shape[0], -1)
            if sampled.shape != (n, self.task_dim):
                raise ValueError(
                    "NPDR posterior sample shape mismatch. "
                    f"Expected {(n, self.task_dim)}, got {tuple(sampled.shape)}."
                )
            if not torch.isfinite(sampled).all():
                raise RuntimeError("NPDR posterior produced non-finite samples.")

            # Enforce worm search-space consistency explicitly.
            for i in range(self.task_dim):
                low = float(self.get_task_lower_bound(i))
                high = float(self.get_task_upper_bound(i))
                comp = sampled[:, i]
                if torch.any((comp < low) | (comp > high)):
                    cmin = float(comp.min().item())
                    cmax = float(comp.max().item())
                    raise RuntimeError(
                        f"NPDR posterior sampled {self.dyn_ind_to_name[i]} values "
                        f"outside search bounds [{low}, {high}]. "
                        f"Observed range: [{cmin}, {cmax}]."
                    )
            return sampled

        # Truncated normal via rejection sampling inside task bounds.
        sampled = torch.empty((n, self.task_dim), dtype=gs.tc_float, device=self.device)
        for i in range(self.task_dim):
            low = float(self.get_task_lower_bound(i))
            high = float(self.get_task_upper_bound(i))
            mean = float(self.mean_task[i])
            std = float(self.stdev_task[i])
            if std <= 0.0:
                raise RuntimeError(
                    f"Internal error: non-positive stdev for {self.dyn_ind_to_name[i]} ({std})."
                )

            values = torch.normal(
                mean=mean,
                std=std,
                size=(n,),
                device=self.device,
                dtype=gs.tc_float,
            )
            invalid = (values < low) | (values > high)
            max_resample_rounds = 256
            rounds = 0
            while torch.any(invalid):
                rounds += 1
                if rounds > max_resample_rounds:
                    raise RuntimeError(
                        "Failed to sample truncnorm values within bounds after "
                        f"{max_resample_rounds} rounds for {self.dyn_ind_to_name[i]} "
                        f"(mean={mean}, std={std}, low={low}, high={high})."
                    )
                num_invalid = int(invalid.sum().item())
                values[invalid] = torch.normal(
                    mean=mean,
                    std=std,
                    size=(num_invalid,),
                    device=self.device,
                    dtype=gs.tc_float,
                )
                invalid = (values < low) | (values > high)
            sampled[:, i] = values

        return sampled

    def set_task(self, task, env_ids=None):
        env_ids = self._normalize_env_ids(env_ids)
        if env_ids.numel() == 0:
            return

        if isinstance(task, np.ndarray):
            task = torch.from_numpy(task).to(device=self.device, dtype=gs.tc_float)
        elif not torch.is_tensor(task):
            task = torch.tensor(task, dtype=gs.tc_float, device=self.device)
        else:
            task = task.to(device=self.device, dtype=gs.tc_float)
        if task.ndim == 1:
            if task.shape[0] != self.task_dim:
                raise ValueError(
                    f"1D task must have length {self.task_dim}, got {task.shape[0]}."
                )
            task = task.unsqueeze(0).repeat(env_ids.shape[0], 1)

        self._validate_task_shape(task)
        if self.dr_application_mode == "global_per_reset" and task.shape[0] == 1:
            task = task.repeat(env_ids.shape[0], 1)
        if task.shape[0] != env_ids.shape[0]:
            raise ValueError(
                "Task rows must match env_ids length. "
                f"Got task rows={task.shape[0]}, env_ids={env_ids.shape[0]}."
            )
        self._apply_task_to_material(task, env_ids=env_ids)
        if self.dr_application_mode == "strict_per_env":
            self._current_task[env_ids] = task

    def get_task(self, env_ids=None):
        env_ids = self._normalize_env_ids(env_ids)
        if env_ids.numel() == 0:
            return self._current_task[:0].clone()
        return self._current_task[env_ids].clone()

    def _setup_muscle(self):
        if isinstance(self.worm.material, gs.materials.MPM.Muscle):
            pos = self.worm.get_state().pos[0]
            n_units = self.worm.n_particles
        elif isinstance(self.worm.material, gs.materials.FEM.Muscle):
            pos = self.worm.get_state().pos[0, self.worm.get_el2v()].mean(dim=1)
            n_units = self.worm.n_elements
        else:
            raise NotImplementedError(
                f"Unsupported material type: {type(self.worm.material)}"
            )

        pos_max, pos_min = pos.max(dim=0).values, pos.min(dim=0).values
        pos_range = pos_max - pos_min

        lu_thr, fh_thr = 0.3, 0.6
        muscle_group = torch.zeros((n_units,), dtype=gs.tc_int, device=self.device)
        mask_upper = pos[:, 2] > (pos_min[2] + pos_range[2] * lu_thr)
        mask_fore = pos[:, 1] < (pos_min[1] + pos_range[1] * fh_thr)

        muscle_group[mask_upper & mask_fore] = 0
        muscle_group[mask_upper & ~mask_fore] = 1
        muscle_group[~mask_upper & mask_fore] = 2
        muscle_group[~mask_upper & ~mask_fore] = 3

        muscle_direction = (0.0, 1.0, 0.0)
        self.worm.set_muscle(
            muscle_group=muscle_group,
            muscle_direction=muscle_direction,
        )

    def _get_worm_state(self):
        state = self.worm.get_state()
        pos = state.pos
        if pos.dim() == 2:
            pos = pos.unsqueeze(0)
        elif pos.dim() != 3:
            raise RuntimeError(f"Unexpected pos dims: {pos.dim()}")

        if pos.shape[0] != self.num_envs:
            raise RuntimeError(
                f"pos batch size {pos.shape[0]} != num_envs {self.num_envs}"
            )

        vel = None
        if hasattr(state, "vel") and state.vel is not None:
            vel = state.vel
            if vel.dim() == 2:
                vel = vel.unsqueeze(0)
            if vel.shape[0] != self.num_envs:
                vel = None

        return pos, vel

    def get_tip_y(self, env_idx=0):
        """Return the tip (frontmost) y position for the given env.
        Forward is -y, so tip = min y among all particles.
        """
        pos, _ = self._get_worm_state()
        return pos[env_idx, :, 1].min().item()

    def _compute_obs(self, prev_action_override=None):
        pos, vel = self._get_worm_state()
        com_pos = pos.mean(dim=1)
        assert torch.isfinite(com_pos).all(), "NaN in com_pos"

        if vel is not None:
            com_vel = vel.mean(dim=1)
        else:
            com_vel = (com_pos - self.prev_com_pos) / self.dt
        assert torch.isfinite(com_vel).all(), "NaN in com_vel"

        n_particles = pos.shape[1]
        sorted_idx = torch.argsort(pos[:, :, 1], dim=1)
        q = max(1, n_particles // 4)
        head_idx = sorted_idx[:, :q]
        tail_idx = sorted_idx[:, -q:]

        head_pos = torch.gather(
            pos, 1, head_idx.unsqueeze(-1).expand(-1, -1, 3)
        ).mean(dim=1)
        tail_pos = torch.gather(
            pos, 1, tail_idx.unsqueeze(-1).expand(-1, -1, 3)
        ).mean(dim=1)

        body_axis = head_pos - tail_pos
        axis_xy = body_axis[:, :2]
        axis_xy = axis_xy / axis_xy.norm(dim=1, keepdim=True).clamp(min=1e-6)

        body_height = com_pos[:, 2:3]
        assert torch.isfinite(body_height).all(), "NaN in body_height"

        if prev_action_override is None:
            prev_action = self.prev_action
        else:
            if prev_action_override.shape[-1] < self._prev_action_obs_size:
                pad = torch.zeros(
                    (
                        self.num_envs,
                        self._prev_action_obs_size - prev_action_override.shape[-1],
                    ),
                    dtype=prev_action_override.dtype,
                    device=self.device,
                )
                prev_action = torch.cat([prev_action_override, pad], dim=-1)
            else:
                prev_action = prev_action_override

        obs_parts = [
            com_vel[:, :2],
            axis_xy,
            body_height,
            prev_action,
        ]

        if self.use_gait_params or self.num_obs == 11:
            obs_parts.append(torch.sin(self.phase_buf).unsqueeze(-1))
            obs_parts.append(torch.cos(self.phase_buf).unsqueeze(-1))

        obs = torch.cat(obs_parts, dim=-1)
        return obs, com_pos, com_vel, body_height.squeeze(-1)

    @staticmethod
    def _interp_range(norm01, low, high):
        return low + (high - low) * norm01

    def _policy_to_actuation(self, actions):
        if self.use_gait_params:
            raw = torch.tanh(actions)
            amp01 = 0.5 * (raw[:, 0] + 1.0)
            phase01 = 0.5 * (raw[:, 1] + 1.0)

            self.phase_buf += self.gait_omega
            base_phase = self.phase_buf.unsqueeze(-1)

            if self.gait_actuation_mode == "wave4":
                amp = self._interp_range(amp01, self.wave_amp_min, self.wave_amp_max)
                phi_min = 0.25 * math.pi
                phi_max = 0.90 * math.pi
                phi = self._interp_range(phase01, phi_min, phi_max)
                idx = torch.arange(4, device=self.device, dtype=gs.tc_float)
                act = 0.5 + amp.unsqueeze(-1) * torch.sin(
                    base_phase + idx.unsqueeze(0) * phi.unsqueeze(-1)
                )
                gait_param_for_obs = phase01
                policy_action_for_obs = torch.stack([amp, gait_param_for_obs], dim=-1)

            elif self.gait_actuation_mode == "single3":
                # This is the important patch: reproduce worm.py much more closely.
                # worm.py uses only group 3, offset 0.5, and amplitude ~1.0*sin(...).
                amp = self._interp_range(
                    amp01, self.single3_amp_min, self.single3_amp_max
                )
                phi = math.pi * raw[:, 1]  # [-pi, pi], second action now matters
                act = torch.zeros(
                    (self.num_envs, 4), dtype=gs.tc_float, device=self.device
                )
                act[:, 3] = self.single3_offset + amp * torch.sin(
                    self.phase_buf + phi
                )
                gait_param_for_obs = 0.5 * (phi / math.pi + 1.0)
                policy_action_for_obs = torch.stack([amp, gait_param_for_obs], dim=-1)

            elif self.gait_actuation_mode == "onehot4":
                amp = self._interp_range(amp01, self.onehot_amp_min, self.onehot_amp_max)
                act = torch.zeros(
                    (self.num_envs, 4), dtype=gs.tc_float, device=self.device
                )
                act_val = 0.5 + amp * torch.sin(self.phase_buf)
                active_idx = torch.clamp(
                    torch.floor(phase01 * 4.0).to(torch.long), max=3
                )
                act.scatter_(1, active_idx.unsqueeze(-1), act_val.unsqueeze(-1))
                gait_param_for_obs = phase01
                policy_action_for_obs = torch.stack([amp, gait_param_for_obs], dim=-1)

            else:
                raise RuntimeError(
                    f"Unhandled gait_actuation_mode='{self.gait_actuation_mode}'"
                )

            if self.clamp_actuation:
                act = act.clamp(0.0, 1.0)
            return act, policy_action_for_obs

        act = 0.5 * (torch.tanh(actions) + 1.0)
        act = act.clamp(0.0, 1.0)
        return act, act

    def reset_idx(self, envs_idx=None):
        if envs_idx is None:
            env_ids = None
            mask = None
        else:
            if envs_idx.dtype == torch.bool:
                mask = envs_idx
                env_ids = torch.where(mask)[0]
            else:
                env_ids = envs_idx
                mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                mask[env_ids] = True

        full_reset = mask is None or bool(mask.all())
        if full_reset:
            self._shared_episode_step = 0

        if self.dr_training:
            if self._shared_dr_active and not full_reset:
                pass  # Keep the material: other envs are still mid-episode.
            elif self._shared_dr_active:
                sampled_task = self.sample_task(
                    env_ids=torch.tensor([0], device=self.device, dtype=torch.long)
                )
                self.set_task(
                    sampled_task,
                    env_ids=torch.arange(
                        self.num_envs, device=self.device, dtype=torch.long
                    ),
                )
            else:
                ids_for_sampling = (
                    torch.arange(self.num_envs, device=self.device, dtype=torch.long)
                    if env_ids is None
                    else env_ids
                )
                sampled_task = self.sample_task(env_ids=ids_for_sampling)
                self.set_task(sampled_task, env_ids=ids_for_sampling)

        if env_ids is None or len(env_ids) > 0:
            self._reset_scene(env_ids)

        pos, _ = self._get_worm_state()
        com_pos = pos.mean(dim=1)
        tip_y = pos[:, :, 1].min(dim=1).values

        if mask is None:
            self.nominal_height_buf.copy_(com_pos[:, 2])
            self.spawn_com_buf.copy_(com_pos)
            self.init_com_pos.copy_(com_pos)
            self.init_tip_y.copy_(tip_y)
            self.prev_tip_y.copy_(tip_y)
            self.cum_forward_buf.zero_()
            self.cum_tip_forward_buf.zero_()
            self.prev_act_buf.zero_()
            self.episode_length_buf.zero_()
            self.prev_action.zero_()
            self.phase_buf.zero_()
            self.reset_buf.fill_(False)
            self.last_done_mask.fill_(False)
            self.last_timeout_mask.fill_(False)
            for k in self.episode_sums:
                self.episode_sums[k].zero_()
            self.prev_com_pos.copy_(com_pos)
            self.episode_cum_forward.zero_()
            self.episode_forward_vel.zero_()
            self.episode_cum_tip_forward.zero_()
        else:
            self.nominal_height_buf[mask] = com_pos[mask, 2]
            self.spawn_com_buf[mask] = com_pos[mask]
            self.init_com_pos[mask] = com_pos[mask]
            self.init_tip_y[mask] = tip_y[mask]
            self.prev_tip_y[mask] = tip_y[mask]
            self.cum_forward_buf[mask] = 0.0
            self.cum_tip_forward_buf[mask] = 0.0
            self.prev_act_buf[mask] = 0.0
            self.episode_length_buf[mask] = 0
            self.prev_action[mask] = 0.0
            self.phase_buf[mask] = 0.0
            self.reset_buf[mask] = False
            self.last_done_mask[mask] = False
            self.last_timeout_mask[mask] = False
            for k in self.episode_sums:
                self.episode_sums[k][mask] = 0.0
            self.prev_com_pos[mask] = com_pos[mask]
            self.episode_cum_forward[mask] = 0.0
            self.episode_forward_vel[mask] = 0.0
            self.episode_cum_tip_forward[mask] = 0.0

    def get_obs(self):
        obs, _, _, _ = self._compute_obs()
        self.obs_buf.copy_(obs)
        return self.obs_buf

    def step(self, actions):
        act4, policy_action = self._policy_to_actuation(actions)
        self.actions.copy_(act4)

        for _ in range(self.action_repeat):
            self.worm.set_actuation(act4)
            self.scene.step()

        self.episode_length_buf += 1
        self._shared_episode_step += 1

        obs, com_pos, com_vel, body_height = self._compute_obs(
            prev_action_override=policy_action
        )

        forward_step = self.forward_sign * (
            com_pos[:, self.forward_axis] - self.prev_com_pos[:, self.forward_axis]
        )
        self.episode_cum_forward += forward_step

        cum_forward = self.forward_sign * (
            com_pos[:, self.forward_axis] - self.init_com_pos[:, self.forward_axis]
        )
        self.cum_forward_buf = cum_forward

        forward_vel = self.forward_sign * com_vel[:, self.forward_axis]
        assert torch.isfinite(forward_vel).all(), "NaN in forward_vel"
        self.episode_forward_vel += forward_vel

        pos, _ = self._get_worm_state()
        tip_y = pos[:, :, 1].min(dim=1).values
        tip_forward_step = self.forward_sign * (tip_y - self.prev_tip_y)
        self.episode_cum_tip_forward += tip_forward_step
        tip_cum_forward = self.forward_sign * (tip_y - self.init_tip_y)
        self.cum_tip_forward_buf = tip_cum_forward

        lateral_drift = torch.abs(com_pos[:, self.lateral_axis] - 0.3)
        ctrl_cost = (act4 ** 2).sum(dim=-1)
        assert torch.isfinite(ctrl_cost).all(), "NaN in ctrl_cost"
        act_smooth_cost = ((act4 - self.prev_act_buf) ** 2).sum(dim=-1)
        prev_for_smooth = self.prev_action[:, : policy_action.shape[-1]]
        smooth_cost = ((policy_action - prev_for_smooth) ** 2).sum(dim=-1)
        mean_act = act4.mean(dim=-1)
        idle_penalty = (self.idle_threshold - mean_act).clamp(min=0.0)

        vert_pen = torch.abs(com_vel[:, 2])
        upward_vel_pen = torch.clamp(com_vel[:, 2], min=0.0)
        height_pen = torch.abs(com_pos[:, 2] - self.nominal_height_buf)
        air_pen = torch.clamp(com_pos[:, 2] - self.nominal_height_buf, min=0.0)
        lateral_pen = torch.abs(
            com_pos[:, self.lateral_axis] - self.spawn_com_buf[:, self.lateral_axis]
        )

        if self.reward_mode == "velocity":
            rew_forward = self.w_forward * forward_vel
            rew = rew_forward
            rew_wave = torch.zeros_like(rew_forward)
        elif self.reward_mode == "positive_progress":
            rew_forward = self.w_forward * torch.clamp(forward_step, min=0.0)
            rew = rew_forward
            rew_wave = torch.zeros_like(rew_forward)
        elif self.reward_mode == "signed_progress":
            rew_forward = self.w_forward * forward_step
            rew = rew_forward
            rew_wave = torch.zeros_like(rew_forward)
        elif self.reward_mode == "tip_signed":
            rew_forward = self.w_forward * tip_forward_step
            rew = rew_forward
            rew_wave = torch.zeros_like(rew_forward)
        elif self.reward_mode == "mixed":
            rew_forward = (
                self.w_forward_vel * forward_vel + self.w_forward_step * forward_step
            )
            rew = rew_forward
            rew_wave = torch.zeros_like(rew_forward)
        elif self.reward_mode in ("worm_smooth", "worm_wave"):
            rew_forward = (
                self.w_forward_step * torch.clamp(forward_step, min=0.0)
                + self.w_forward_vel * forward_vel
            )

            if self.reward_mode == "worm_wave":
                wave01 = torch.abs(act4[:, 1] - self.prev_act_buf[:, 0])
                wave12 = torch.abs(act4[:, 2] - self.prev_act_buf[:, 1])
                wave23 = torch.abs(act4[:, 3] - self.prev_act_buf[:, 2])
                wave_error = wave01 + wave12 + wave23
                rew_wave = -self.w_wave * wave_error
            else:
                rew_wave = torch.zeros_like(rew_forward)

            rew = (
                rew_forward
                - self.w_vert * vert_pen
                - self.w_height * height_pen
                - self.w_lateral * lateral_pen
                - self.w_ctrl * ctrl_cost
                - self.w_smooth * smooth_cost
                - 0.5 * self.w_smooth * act_smooth_cost
                - self.w_upward_vel * upward_vel_pen
                - self.w_air * air_pen
                + rew_wave
            )
        else:
            raise ValueError(f"Unknown reward_mode: {self.reward_mode}")

        rew_ctrl = -self.w_ctrl * ctrl_cost
        rew_smooth = -self.w_smooth * smooth_cost
        rew_idle = -self.w_idle * idle_penalty
        rew_center = -0.1 * lateral_drift
        rew_upward = -self.w_upward_vel * upward_vel_pen
        rew_air = -self.w_air * air_pen
        terminal_bonus = torch.zeros_like(rew_forward)

        self.episode_sums["rew_forward"] += rew_forward
        self.episode_sums["rew_ctrl"] += rew_ctrl
        self.episode_sums["rew_smooth"] += rew_smooth
        self.episode_sums["rew_idle"] += rew_idle

        done = body_height < 0.02
        done |= body_height > 0.25
        done |= torch.abs(com_pos[:, 0] - 0.3) > 0.40
        done |= torch.abs(com_pos[:, 1] - 0.3) > 0.80

        if self._shared_dr_active:
            time_outs = torch.full_like(
                done, self._shared_episode_step >= self.max_episode_length
            )
        else:
            time_outs = self.episode_length_buf >= self.max_episode_length
        done |= time_outs

        if not torch.isfinite(com_pos).all():
            raise RuntimeError("NaN detected in com_pos")

        self.last_done_mask.copy_(done)
        self.last_timeout_mask.copy_(time_outs)
        if torch.any(done):
            self.last_terminal_com_pos[done] = com_pos[done]
            self.last_terminal_tip_y[done] = tip_y[done]
            self.last_terminal_cum_forward[done] = self.cum_forward_buf[done]
            self.last_terminal_cum_tip_forward[done] = self.cum_tip_forward_buf[done]

        terminal_progress_source = (
            self.cum_tip_forward_buf if self.reward_mode == "tip_signed" else self.cum_forward_buf
        )
        if self.timeout_terminal_bonus_only:
            terminal_bonus = torch.where(
                time_outs,
                self.w_terminal_progress * terminal_progress_source,
                terminal_bonus,
            )
        else:
            terminal_bonus = torch.where(
                done,
                self.w_terminal_progress * terminal_progress_source,
                terminal_bonus,
            )

        if self.reward_mode in ("worm_smooth", "worm_wave"):
            self.rew_buf = rew + rew_idle + rew_center + terminal_bonus
        else:
            self.rew_buf = (
                rew_forward
                + rew_ctrl
                + rew_smooth
                + rew_idle
                + rew_center
                + rew_upward
                + rew_air
                + terminal_bonus
            )
        assert torch.isfinite(self.rew_buf).all(), "NaN in rew_buf"

        self.extras["step_rew_forward"] = rew_forward.mean().item()
        self.extras["step_rew_ctrl"] = rew_ctrl.mean().item()
        self.extras["step_rew_smooth"] = rew_smooth.mean().item()
        self.extras["step_rew_idle"] = rew_idle.mean().item()
        self.extras["step_rew_center"] = rew_center.mean().item()
        self.extras["step_rew_terminal"] = terminal_bonus.mean().item()
        self.extras["step_rew_upward_vel"] = rew_upward.mean().item()
        self.extras["step_rew_air"] = rew_air.mean().item()
        self.extras["step_forward_step"] = forward_step.mean().item()
        self.extras["step_forward_vel"] = forward_vel.mean().item()
        self.extras["step_cum_forward"] = self.cum_forward_buf.mean().item()
        self.extras["step_cum_tip_forward"] = self.cum_tip_forward_buf.mean().item()
        self.extras["step_body_height"] = body_height.mean().item()
        self.extras["step_mean_act"] = mean_act.mean().item()

        if self.reward_mode in ("worm_smooth", "worm_wave"):
            self.extras["step_rew_vert"] = (-self.w_vert * vert_pen).mean().item()
            self.extras["step_rew_height"] = (-self.w_height * height_pen).mean().item()
            self.extras["step_rew_lateral"] = (-self.w_lateral * lateral_pen).mean().item()
        else:
            self.extras.pop("step_rew_vert", None)
            self.extras.pop("step_rew_height", None)
            self.extras.pop("step_rew_lateral", None)

        if self.reward_mode == "worm_wave":
            self.extras["step_rew_wave"] = rew_wave.mean().item()
        else:
            self.extras.pop("step_rew_wave", None)

        self.episode_sums["rew_total"] += self.rew_buf
        self.reset_buf.copy_(done)
        done_ret = self.reset_buf.clone()

        env_ids = torch.where(done)[0]
        if len(env_ids) > 0:
            ep = {
                "rew_forward": self.episode_sums["rew_forward"][done].mean().item(),
                "rew_ctrl": self.episode_sums["rew_ctrl"][done].mean().item(),
                "rew_smooth": self.episode_sums["rew_smooth"][done].mean().item(),
                "rew_idle": self.episode_sums["rew_idle"][done].mean().item(),
                "cum_forward": self.episode_cum_forward[done].mean().item(),
                "cum_tip_forward": self.episode_cum_tip_forward[done].mean().item(),
                "forward_vel": (
                    self.episode_forward_vel[done].mean().item()
                    / self.episode_length_buf[done].float().mean().item()
                ),
                "cum_forward_terminal": self.cum_forward_buf[done].mean().item(),
                "cum_tip_forward_terminal": self.cum_tip_forward_buf[done].mean().item(),
                "rew_total": self.episode_sums["rew_total"][done].mean().item(),
                "episode_length": self.episode_length_buf[done].float().mean().item(),
                "terminal_tip_y": tip_y[done].mean().item(),
                "terminal_body_height": body_height[done].mean().item(),
                "terminated_on_timeout_fraction": time_outs[done].float().mean().item(),
            }
            if self.reward_mode in ("worm_smooth", "worm_wave"):
                ep["rew_height"] = height_pen[done].mean().item()
                ep["height"] = com_pos[done, 2].mean().item()
                ep["rew_vert"] = vert_pen[done].mean().item()
                ep["rew_lateral"] = lateral_pen[done].mean().item()
                ep["rew_upward_vel"] = upward_vel_pen[done].mean().item()
                ep["rew_air"] = air_pen[done].mean().item()
            if self.reward_mode == "worm_wave":
                ep["rew_wave"] = rew_wave[done].mean().item()
            self.extras["episode"] = ep
        else:
            self.extras.pop("episode", None)

        alive = ~done
        self.prev_com_pos[alive] = com_pos[alive]
        self.prev_tip_y[alive] = tip_y[alive]
        if policy_action.shape[-1] == self._prev_action_obs_size:
            self.prev_action[alive] = policy_action[alive]
        else:
            self.prev_action[alive, : policy_action.shape[-1]] = policy_action[alive]
            self.prev_action[alive, policy_action.shape[-1] :] = 0.0
        self.prev_act_buf[alive] = act4[alive]

        if len(env_ids) > 0:
            self.reset_idx(done)
            reset_obs, _, _, _ = self._compute_obs()
            obs[done] = reset_obs[done]
        assert torch.isfinite(obs).all(), "NaN in observations"
        self.obs_buf.copy_(obs)
        self.extras["observations"]["critic"] = self.obs_buf
        self.extras["time_outs"] = time_outs.to(dtype=gs.tc_float)
        self.extras["last_done_mask"] = self.last_done_mask.clone()
        self.extras["last_timeout_mask"] = self.last_timeout_mask.clone()
        self.extras["terminal_cum_forward"] = self.last_terminal_cum_forward.clone()
        self.extras["terminal_cum_tip_forward"] = self.last_terminal_cum_tip_forward.clone()
        self.extras["terminal_tip_y"] = self.last_terminal_tip_y.clone()
        self.extras["terminal_com_pos"] = self.last_terminal_com_pos.clone()

        return self.obs_buf, self.rew_buf, done_ret, self.extras

    def get_observations(self):
        self.extras["observations"]["critic"] = self.obs_buf
        return self.obs_buf, self.extras

    def get_privileged_observations(self):
        return None

    def reset(self):
        self.reset_idx()
        self.get_obs()
        return self.obs_buf, None

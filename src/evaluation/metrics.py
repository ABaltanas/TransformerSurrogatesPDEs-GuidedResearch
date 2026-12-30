"""Solid mechanics PDE error metrics calculator."""

from typing import Dict, Optional, Tuple
import numpy as np

from src.evaluation.interfaces import PhysicalMetricsCalculator

SUPPORTED_EVAL_COST_METRICS: Tuple[str, ...] = (
    "all",
    "global_rel_l2",
    "joint_4channel",
    "plt",
    "plt_traj_4channel",
    "updet",
    "smart",
)

EVAL_COST_METRIC_KEYS: Dict[str, str] = {
    "global_rel_l2": "rel_l2_overall",
    "joint_4channel": "joint_4channel_rel_l2",
    "plt": "plt_per_sample_rel_l2",
    "plt_traj_4channel": "plt_traj_4channel_rel_l2",
    "updet": "updet_channel_rel_l2",
    "smart": "smart_combined_rel_l2",
}


class PlasticityMetricsCalculator(PhysicalMetricsCalculator):
    """Calculates quantitative scientific error metrics on physical displacement fields.

    Computes both the unified physical benchmark metrics (pure displacement Rel-L2,
    joint 4-channel Rel-L2, surface/volume Rel-L2, L-infinity, Sobolev H1) and the
    three paper-native evaluation objectives (PLT per-sample Frobenius Rel-L2,
    uPDEt channel-averaged Rel-L2, and SMART combined surface+volume Rel-L2) on the
    same reconstructed physical displacement fields in millimeters.

    Parameters
    ----------
    eps : float, default=1e-8
        Numerical stability constant for standard relative L2 denominators.
    smart_eps : float, default=1e-5
        Minimum squared-norm floor used by SMART's native channel-wise relative L2.
    """

    def __init__(self, eps: float = 1e-8, smart_eps: float = 1e-5) -> None:
        self.eps = float(eps)
        self.smart_eps = float(smart_eps)

    def _detect_top_surface_index(
        self,
        initial_mesh: Optional[np.ndarray],
    ) -> int:
        """Detect axis-2 index corresponding to the top contacting surface."""
        if (
            initial_mesh is not None
            and initial_mesh.ndim == 4
            and initial_mesh.shape[2] > 1
        ):
            if np.mean(initial_mesh[:, :, 0, 1]) > np.mean(initial_mesh[:, :, -1, 1]):
                return 0
        return -1

    def _split_surface_and_volume(
        self,
        field_sample: np.ndarray,
        top_idx: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Split a single ``(nx, ny, C)`` sample into flattened surface and volume arrays."""
        if top_idx == 0:
            surf = field_sample[:, 0, :]
            vol = field_sample[:, 1:, :].reshape(-1, field_sample.shape[-1])
        else:
            surf = field_sample[:, -1, :]
            vol = field_sample[:, :-1, :].reshape(-1, field_sample.shape[-1])
        return surf, vol

    def compute_metrics(
        self,
        pred_phys: Dict[str, np.ndarray],
        target_phys: Dict[str, np.ndarray],
        initial_mesh: np.ndarray,
        simulation_idx: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Compute comprehensive suite of physical accuracy metrics.

        Parameters
        ----------
        pred_phys : Dict[str, np.ndarray]
            Physical predictions dictionary containing 'displacements' (N, 101, 31, 2).
        target_phys : Dict[str, np.ndarray]
            Physical ground-truth dictionary containing 'displacements' (N, 101, 31, 2).
        initial_mesh : np.ndarray
            Reference undeformed grid coordinates (N, 101, 31, 2).
        simulation_idx : Optional[np.ndarray], default=None
            Optional per-snapshot trajectory ID array of shape ``(N,)`` or
            ``(N, 1)`` for grouping timesteps into full trajectories when
            computing PLT paper Figure 3 / Table 2 ``full_trajectory_relative_l2``.

        Returns
        -------
        Dict[str, float]
            Evaluated metrics dictionary including unified physical metrics and
            paper-native evaluation metrics (PLT, PLT Fig. 3 traj 4-ch, uPDEt, SMART).
        """
        pred_u = pred_phys["displacements"].astype(np.float64)
        true_u = target_phys["displacements"].astype(np.float64)

        rel_l2 = self.compute_relative_l2(pred_u, true_u)
        joint_4channel_l2 = self.compute_joint_4channel_relative_l2(
            pred_u,
            true_u,
            initial_mesh,
        )
        l_inf = self.compute_l_infinity(pred_u, true_u)
        surf_vol_dict = self.compute_surface_vs_volume(pred_u, true_u, initial_mesh)
        h1_norm = self.compute_sobolev_h1(pred_u, true_u)
        plt_l2 = self.compute_plt_per_sample_relative_l2(pred_u, true_u)
        plt_traj_4ch_l2 = self.compute_plt_trajectory_4channel_relative_l2(
            pred_u,
            true_u,
            initial_mesh=initial_mesh,
            simulation_idx=simulation_idx,
        )
        updet_l2 = self.compute_updet_channel_relative_l2(pred_u, true_u, initial_mesh)
        smart_l2 = self.compute_smart_combined_relative_l2(pred_u, true_u, initial_mesh)

        return {
            "rel_l2_overall": rel_l2,
            "joint_4channel_rel_l2": joint_4channel_l2,
            "l_inf_max_mm": l_inf,
            "surface_rel_l2": surf_vol_dict["surface_rel_l2"],
            "volume_rel_l2": surf_vol_dict["volume_rel_l2"],
            "sobolev_h1_semi_norm": h1_norm,
            "plt_per_sample_rel_l2": plt_l2,
            "plt_traj_4channel_rel_l2": plt_traj_4ch_l2,
            "updet_channel_rel_l2": updet_l2,
            "smart_combined_rel_l2": smart_l2,
        }

    def compute_plt_trajectory_4channel_relative_l2(
        self,
        pred_u: np.ndarray,
        true_u: np.ndarray,
        initial_mesh: Optional[np.ndarray] = None,
        simulation_idx: Optional[np.ndarray] = None,
    ) -> float:
        """Compute exact PLT paper Figure 3 / Table 2 full-trajectory 4-channel Rel-L2.

        Matches ``full_trajectory_relative_l2`` in
        ``external/PLT/experiments/Plasticity/codes/evaluate_plt.py`` and
        ``per_sample_relative_l2`` in
        ``external/PLT/experiments/structured_common/metrics.py``:
        constructs 4-channel physical tensors ``Y = [X_0 + u_x, Y_0 + u_y, u_x, u_y]``
        and ``Y_hat = [X_0 + u_hat_x, Y_0 + u_hat_y, u_hat_x, u_hat_y]`` across all
        timesteps (including ``t = 0`` with no norm threshold filter), groups
        snapshots by ``simulation_idx`` into per-trajectory tensors of shape
        ``(T, nx, ny, 4)``, and averages ``||Y_hat_m - Y_m||_F / (||Y_m||_F + eps)``
        across all trajectories.

        Parameters
        ----------
        pred_u : np.ndarray
            Predicted physical displacements of shape ``(N, nx, ny, 2)``.
        true_u : np.ndarray
            Ground-truth physical displacements of shape ``(N, nx, ny, 2)``.
        initial_mesh : Optional[np.ndarray], default=None
            Reference undeformed mesh coordinates of shape ``(N, nx, ny, 2)``,
            ``(1, nx, ny, 2)``, or ``(nx, ny, 2)``.
        simulation_idx : Optional[np.ndarray], default=None
            Per-snapshot simulation trajectory identifier of shape ``(N,)`` or
            ``(N, 1)``. When omitted, each snapshot is evaluated individually
            without filtering ``t = 0``.

        Returns
        -------
        float
            Mean full-trajectory 4-channel relative Frobenius L2 error.
        """
        num_samples = int(pred_u.shape[0])
        if num_samples == 0:
            return 0.0

        pred_u64 = np.asarray(pred_u, dtype=np.float64)
        true_u64 = np.asarray(true_u, dtype=np.float64)

        if initial_mesh is None:
            mesh_arr = np.zeros_like(true_u64)
        else:
            mesh_raw = np.asarray(initial_mesh, dtype=np.float64)
            if mesh_raw.ndim == 4 and mesh_raw.shape[0] == num_samples:
                mesh_arr = mesh_raw
            elif mesh_raw.ndim == 4 and mesh_raw.shape[0] == 1:
                mesh_arr = np.broadcast_to(mesh_raw, true_u64.shape)
            elif mesh_raw.ndim == 3:
                mesh_arr = np.broadcast_to(mesh_raw[np.newaxis, ...], true_u64.shape)
            else:
                raise ValueError(
                    f"Incompatible initial_mesh shape {mesh_raw.shape} for "
                    f"pred_u shape {pred_u64.shape}."
                )

        y_true = np.concatenate([mesh_arr + true_u64, true_u64], axis=-1)
        y_pred = np.concatenate([mesh_arr + pred_u64, pred_u64], axis=-1)

        if simulation_idx is not None:
            sim_ids = np.asarray(simulation_idx).reshape(-1)
            if sim_ids.shape[0] != num_samples:
                raise ValueError(
                    f"simulation_idx length ({sim_ids.shape[0]}) does not match "
                    f"number of samples ({num_samples})."
                )
            traj_errors = []
            for sid in np.unique(sim_ids):
                mask = sim_ids == sid
                diff = float(np.linalg.norm(y_pred[mask] - y_true[mask]))
                denom = float(np.linalg.norm(y_true[mask]))
                traj_errors.append(diff / max(denom, self.eps))
            return float(np.mean(traj_errors)) if traj_errors else 0.0

        sample_errors = []
        for i in range(num_samples):
            diff = float(np.linalg.norm(y_pred[i] - y_true[i]))
            denom = float(np.linalg.norm(y_true[i]))
            sample_errors.append(diff / max(denom, self.eps))
        return float(np.mean(sample_errors)) if sample_errors else 0.0

    def compute_joint_4channel_relative_l2(
        self,
        pred_u: np.ndarray,
        true_u: np.ndarray,
        initial_mesh: Optional[np.ndarray] = None,
    ) -> float:
        """Compute mean Joint 4-Channel relative L2 error across deformed samples.

        Evaluates the standard literature formulation (Geo-FNO, Transolver, PLT):
            Rel-L2 = ||Y_hat - Y||_2 / ||Y||_2
        where:
            Y = [x0 + u, u] = [x, y, u_x, u_y]
            Y_hat = [x0 + u_hat, u_hat] = [x_hat, y_hat, u_hat_x, u_hat_y]

        Ignores undeformed initial reference states (norm < 0.1 mm) consistent with
        compute_relative_l2.
        """
        num_samples = pred_u.shape[0]
        sample_errors = []

        for i in range(num_samples):
            norm_u = np.linalg.norm(true_u[i])
            if norm_u < 0.1:
                continue

            if initial_mesh is not None:
                if initial_mesh.ndim == 4 and initial_mesh.shape[0] > 1:
                    mesh_i = initial_mesh[i]
                elif initial_mesh.ndim == 4 and initial_mesh.shape[0] == 1:
                    mesh_i = initial_mesh[0]
                else:
                    mesh_i = initial_mesh
            else:
                mesh_i = np.zeros_like(true_u[i])

            y_true_i = np.concatenate([mesh_i + true_u[i], true_u[i]], axis=-1)
            y_pred_i = np.concatenate([mesh_i + pred_u[i], pred_u[i]], axis=-1)

            diff = np.linalg.norm(y_pred_i - y_true_i)
            norm_y = np.linalg.norm(y_true_i)

            sample_errors.append(diff / (norm_y + self.eps))

        return float(np.mean(sample_errors)) if sample_errors else 0.0

    def compute_relative_l2(self, pred_u: np.ndarray, true_u: np.ndarray) -> float:
        """Compute mean relative L2 Frobenius error across deformed samples.

        Ignores undeformed initial reference states (norm < 0.1 mm) to prevent
        division by numerical noise near zero displacement.
        """
        num_samples = pred_u.shape[0]
        sample_errors = []

        for i in range(num_samples):
            norm = np.linalg.norm(true_u[i])
            if norm < 0.1:
                continue
            diff = np.linalg.norm(pred_u[i] - true_u[i])
            sample_errors.append(diff / (norm + self.eps))

        return float(np.mean(sample_errors)) if sample_errors else 0.0

    def compute_plt_per_sample_relative_l2(
        self,
        pred_u: np.ndarray,
        true_u: np.ndarray,
    ) -> float:
        """Compute PLT's native per-sample relative Frobenius L2 on physical fields.

        Matches ``PLTPerSampleRelL2LossEngine`` evaluated in physical millimeters
        across deformed samples (``||true_u[i]||_F >= 0.1 mm``).

        Parameters
        ----------
        pred_u : np.ndarray
            Predicted physical displacements of shape ``(N, nx, ny, C)``.
        true_u : np.ndarray
            Ground-truth physical displacements of shape ``(N, nx, ny, C)``.

        Returns
        -------
        float
            Mean per-sample relative Frobenius L2 error across deformed samples.
        """
        return self.compute_relative_l2(pred_u, true_u)

    def compute_updet_channel_relative_l2(
        self,
        pred_u: np.ndarray,
        true_u: np.ndarray,
        initial_mesh: Optional[np.ndarray] = None,
    ) -> float:
        """Compute uPDEt's native channel-averaged relative L2 (Paper Eq. 6).

        Mirrors ``UPDEtChannelRelL2LossEngine(eps=self.eps)`` in physical mm:
        computes spatial-node L2 relative errors per channel on the top contacting
        surface and interior volume partitions, averaging with equal
        ``1 / (C_s + C_v)`` weighting across deformed samples
        (``||true_u[i]||_F >= 0.1 mm``).

        Parameters
        ----------
        pred_u : np.ndarray
            Predicted physical displacements of shape ``(N, nx, ny, C)``.
        true_u : np.ndarray
            Ground-truth physical displacements of shape ``(N, nx, ny, C)``.
        initial_mesh : Optional[np.ndarray], default=None
            Initial coordinates used to identify the top contacting surface index.

        Returns
        -------
        float
            Mean channel-averaged relative L2 error across deformed samples.
        """
        num_samples = pred_u.shape[0]
        top_idx = self._detect_top_surface_index(initial_mesh)
        sample_errors = []

        for i in range(num_samples):
            if np.linalg.norm(true_u[i]) < 0.1:
                continue
            s_pred, v_pred = self._split_surface_and_volume(pred_u[i], top_idx)
            s_true, v_true = self._split_surface_and_volume(true_u[i], top_idx)

            s_rel = np.linalg.norm(s_pred - s_true, axis=0) / (
                np.linalg.norm(s_true, axis=0) + self.eps
            )
            v_rel = np.linalg.norm(v_pred - v_true, axis=0) / (
                np.linalg.norm(v_true, axis=0) + self.eps
            )
            sample_errors.append(float(np.mean(np.concatenate([s_rel, v_rel], axis=0))))

        return float(np.mean(sample_errors)) if sample_errors else 0.0

    def compute_smart_combined_relative_l2(
        self,
        pred_u: np.ndarray,
        true_u: np.ndarray,
        initial_mesh: Optional[np.ndarray] = None,
    ) -> float:
        """Compute SMART's native combined surface + volume channel-wise relative L2.

        Mirrors ``SMARTCombinedRelL2LossEngine(eps=self.smart_eps)`` in physical mm:
        evaluates channel-wise relative L2 over spatial nodes with squared-norm
        floor ``self.smart_eps`` independently on surface and volume partitions and
        sums ``loss_surf + loss_vol`` across deformed samples
        (``||true_u[i]||_F >= 0.1 mm``).

        Parameters
        ----------
        pred_u : np.ndarray
            Predicted physical displacements of shape ``(N, nx, ny, C)``.
        true_u : np.ndarray
            Ground-truth physical displacements of shape ``(N, nx, ny, C)``.
        initial_mesh : Optional[np.ndarray], default=None
            Initial coordinates used to identify the top contacting surface index.

        Returns
        -------
        float
            Mean SMART combined relative L2 error across deformed samples.
        """
        num_samples = pred_u.shape[0]
        top_idx = self._detect_top_surface_index(initial_mesh)
        sample_errors = []

        for i in range(num_samples):
            if np.linalg.norm(true_u[i]) < 0.1:
                continue
            s_pred, v_pred = self._split_surface_and_volume(pred_u[i], top_idx)
            s_true, v_true = self._split_surface_and_volume(true_u[i], top_idx)

            s_norm_sq = np.maximum(np.sum(s_true ** 2, axis=0), self.smart_eps)
            s_diff_sq = np.sum((s_pred - s_true) ** 2, axis=0)
            loss_surf = float(np.mean(np.sqrt(s_diff_sq / s_norm_sq)))

            v_norm_sq = np.maximum(np.sum(v_true ** 2, axis=0), self.smart_eps)
            v_diff_sq = np.sum((v_pred - v_true) ** 2, axis=0)
            loss_vol = float(np.mean(np.sqrt(v_diff_sq / v_norm_sq)))

            sample_errors.append(loss_surf + loss_vol)

        return float(np.mean(sample_errors)) if sample_errors else 0.0

    def compute_l_infinity(self, pred_u: np.ndarray, true_u: np.ndarray) -> float:
        """Compute the maximum pointwise absolute error in millimeters."""
        diff = np.abs(pred_u - true_u)
        return float(np.max(diff))

    def compute_surface_vs_volume(
        self,
        pred_u: np.ndarray,
        true_u: np.ndarray,
        initial_mesh: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Compute partitioned relative L2 errors on contact surface vs. continuum volume."""
        num_samples = pred_u.shape[0]
        top_idx = self._detect_top_surface_index(initial_mesh)

        surf_errors = []
        vol_errors = []

        for i in range(num_samples):
            if top_idx == 0:
                s_true = true_u[i, :, 0, :]
                s_pred = pred_u[i, :, 0, :]
                v_true = true_u[i, :, 1:, :]
                v_pred = pred_u[i, :, 1:, :]
            else:
                s_true = true_u[i, :, -1, :]
                s_pred = pred_u[i, :, -1, :]
                v_true = true_u[i, :, :-1, :]
                v_pred = pred_u[i, :, :-1, :]

            s_norm = np.linalg.norm(s_true)
            if s_norm >= 0.05:
                s_diff = np.linalg.norm(s_pred - s_true)
                surf_errors.append(s_diff / (s_norm + self.eps))

            v_norm = np.linalg.norm(v_true)
            if v_norm >= 0.05:
                v_diff = np.linalg.norm(v_pred - v_true)
                vol_errors.append(v_diff / (v_norm + self.eps))

        return {
            "surface_rel_l2": float(np.mean(surf_errors)) if surf_errors else 0.0,
            "volume_rel_l2": float(np.mean(vol_errors)) if vol_errors else 0.0,
        }

    def compute_sobolev_h1(self, pred_u: np.ndarray, true_u: np.ndarray) -> float:
        """Compute Sobolev H1 semi-norm error evaluating finite difference deformation gradients."""
        num_samples = pred_u.shape[0]
        h1_errors = []

        for i in range(num_samples):
            true_grad_x, true_grad_y = np.gradient(true_u[i], axis=(0, 1))
            norm_grad = np.sqrt(
                np.sum(true_grad_x ** 2) + np.sum(true_grad_y ** 2)
            )
            if norm_grad < 1e-4:
                continue

            pred_grad_x, pred_grad_y = np.gradient(pred_u[i], axis=(0, 1))
            diff_grad = np.sqrt(
                np.sum((pred_grad_x - true_grad_x) ** 2)
                + np.sum((pred_grad_y - true_grad_y) ** 2)
            )

            h1_errors.append(diff_grad / (norm_grad + self.eps))

        return float(np.mean(h1_errors)) if h1_errors else 0.0

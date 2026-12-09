"""Experimental joint world-frame and listener-fixed spatial scene mixture.

World directions rotate with known listener yaw. Listener-fixed components use
real stereo pans and optionally fixed relative spatial templates. A uniform
component absorbs unexplained TF points. All coherent components pay a model
selection penalty. This is not a semantic UI detector; unmodeled stereo effects
and source movement can remain ambiguous.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class SceneObservation:
    world_projection: np.ndarray
    listener_projection: np.ndarray
    weights: np.ndarray
    active_frames: int
    yaw_span_deg: float
    point_yaws_deg: np.ndarray | None = None


class JointSceneMixture:
    def __init__(self, spatial_model, *, pan_ratios=None, spatial_listener_templates=False):
        self.spatial = spatial_model
        self.angles = spatial_model.angles
        ratios = np.asarray(2. ** np.arange(-3, 3.01, .5) if pan_ratios is None else pan_ratios, float)
        if ratios.ndim != 1 or not len(ratios) or not np.all(np.isfinite(ratios)) or np.any(ratios <= 0) or len(np.unique(ratios)) != len(ratios):
            raise ValueError('左右声像比例必须有限、为正且不重复')
        self.pan_ratios = ratios
        q = np.column_stack((np.ones(len(ratios)), ratios))
        self.listener_q = q / np.linalg.norm(q, axis=-1, keepdims=True)
        self.listener_definitions = [{'kind': 'real_pan', 'right_left_ratio': float(r)} for r in ratios]
        self.listener_steering = np.repeat(self.listener_q[:, None, :], spatial_model.q.shape[1], axis=1).astype(complex)
        self.spatial_listener_templates = spatial_listener_templates
        if spatial_listener_templates:
            self.listener_steering = np.concatenate((self.listener_steering, spatial_model.q), axis=0)
            self.listener_definitions.extend({'kind': 'fixed_relative_spatial_template', 'relative_angle_deg': float(a)} for a in self.angles)
            overlap = np.abs(np.einsum('ifc,jfc->ijf', self.listener_steering.conj(), self.listener_steering)) ** 2
            weights = spatial_model.frequency_weights / spatial_model.frequency_weights.sum()
            self.listener_distance = np.clip(1 - overlap @ weights, 0, 1)

    def observe_view(self, spectra):
        model = self.spatial
        x = np.asarray(spectra)
        if x.ndim != 3 or x.shape[1:] != (len(model.mask), 2) or not np.all(np.isfinite(x)):
            raise ValueError('频谱必须是有限的[时间,频率,双声道]数组')
        y = x[:, model.mask].astype(np.complex128, copy=True)
        power = np.sum(np.abs(y) ** 2, axis=-1)
        energy = np.sum(power, axis=1)
        if not len(energy) or energy.max() <= 1e-12:
            return SceneObservation(np.empty((len(self.angles), 0)), np.empty((len(self.listener_definitions), 0)), np.empty(0), 0, 0.)
        active = energy >= max(float(energy.max()) * .01, 1e-12)
        y, power = y[active], power[active]
        y /= np.sqrt(np.maximum(power[..., None], 1e-30))
        a = np.clip(np.abs(np.einsum('afc,tfc->atf', model.q.conj(), y, optimize=True)) ** 2, 0, 1)
        h = np.clip(np.abs(np.einsum('hfc,tfc->htf', self.listener_steering.conj(), y, optimize=True)) ** 2, 0, 1)
        weights = np.sqrt(power) * model.frequency_weights[None]
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-30)
        retained = power >= max(float(power.max()) * 1e-5, 1e-12)
        a, h, weights = a[:, retained], h[:, retained], weights[retained]
        stride = max(1, int(np.ceil(len(weights) / model.max_points)))
        a, h, weights = a[:, ::stride], h[:, ::stride], weights[::stride]
        weights = weights / max(float(weights.sum()), 1e-30)
        return SceneObservation(a, h, weights, int(np.count_nonzero(active)), 0.)

    def join_views(self, observations, yaws_deg):
        yaws = np.asarray(yaws_deg, float)
        if len(observations) != len(yaws) or not len(yaws) or not np.all(np.isfinite(yaws)):
            raise ValueError('朝向与观测必须有效且一一对应')
        world, listener, weights, frames, informative_yaws, point_yaws = [], [], [], 0, [], []
        for obs, yaw in zip(observations, yaws):
            if obs.world_projection.shape != (len(self.angles), len(obs.weights)) or obs.listener_projection.shape != (len(self.listener_definitions), len(obs.weights)):
                raise ValueError('观测尺寸不匹配')
            mapping = []
            for angle in self.angles:
                delta = np.abs((self.angles - (angle - yaw) + 180) % 360 - 180)
                i = int(np.argmin(delta))
                if delta[i] > 1e-6:
                    raise ValueError('有限方向网格不支持该朝向，不可四舍五入')
                mapping.append(i)
            if len(obs.weights):
                world.append(obs.world_projection[mapping])
                listener.append(obs.listener_projection)
                weights.append(obs.weights / max(float(obs.weights.sum()), 1e-30))
                frames += obs.active_frames
                informative_yaws.append(yaw)
                point_yaws.append(np.full(len(obs.weights), (yaw + 180) % 360 - 180))
        measured = np.asarray(informative_yaws)
        span = float(np.max(np.abs((measured[:, None] - measured[None] + 180) % 360 - 180))) if len(measured) else 0.
        if not weights:
            return SceneObservation(np.empty((len(self.angles), 0)), np.empty((len(self.listener_definitions), 0)), np.empty(0), 0, span)
        return SceneObservation(np.concatenate(world, axis=1), np.concatenate(listener, axis=1),
            np.concatenate(weights) / len(weights), frames, span, np.concatenate(point_yaws))

    def fit_candidates(self, obs, concentration=.02, *, iterations=16, max_listener_components=2, fixed_listener_indices=None):
        e = concentration
        if not np.isfinite(e) or e <= 0 or iterations < 1 or max_listener_components not in (0, 1, 2):
            raise ValueError('混合模型参数无效')
        if fixed_listener_indices is not None and (len(fixed_listener_indices) > max_listener_components or
                len(set(fixed_listener_indices)) != len(fixed_listener_indices) or
                any(not isinstance(i, (int, np.integer)) or not 0 <= i < len(self.listener_definitions) for i in fixed_listener_indices)):
            raise ValueError('固定听者分量索引无效')
        if not len(obs.weights):
            return [{'indices': [], 'listener_indices': [], 'log_likelihood': 0., 'mixture_weights': [1.]}]
        density = lambda p: e * (1 + e) / np.maximum(1 + e - p, 1e-15) ** 2
        d_world, d_head = density(obs.world_projection), density(obs.listener_projection)
        # Select at most two distinct listener-fixed proposals without truth.
        # Final selection compares zero/one/two listener-fixed components.
        scores = np.log(.9 * d_head + .1) @ obs.weights
        proposals = []
        for i in np.argsort(-scores):
            distinct = (all(self.listener_distance[i, j] >= .03 for j in proposals) if self.spatial_listener_templates else
                        all(abs(np.log2(self.pan_ratios[i] / self.pan_ratios[j])) >= 1 for j in proposals))
            if distinct:
                proposals.append(int(i))
            if len(proposals) == max_listener_components:
                break
        if fixed_listener_indices is not None:
            proposals = list(fixed_listener_indices)
        elif max_listener_components == 0:
            proposals = []
        candidates = []
        for nw in (0, 1, 2):
            world_sets = list(combinations(range(len(self.angles)), nw))
            for nh in ([len(proposals)] if fixed_listener_indices is not None else range(len(proposals) + 1)):
                head_sets = list(combinations(proposals, nh))
                sets = [(w, h) for w in world_sets for h in head_sets]
                coherent = nw + nh
                if not coherent:
                    candidates.append({'indices': [], 'listener_indices': [], 'log_likelihood': 0., 'mixture_weights': [1.]})
                    continue
                d = np.stack([np.concatenate((d_world[list(w)], d_head[list(h)], np.ones((1, len(obs.weights)))), axis=0) for w, h in sets])
                prior = np.full((len(sets), coherent + 1), .9 / coherent)
                prior[:, -1] = .1
                for _ in range(iterations):
                    joint = prior[..., None] * d
                    posterior = joint / np.maximum(joint.sum(axis=1, keepdims=True), 1e-30)
                    prior = np.maximum(np.einsum('mkn,n->mk', posterior, obs.weights), 1e-8)
                    prior /= prior.sum(axis=1, keepdims=True)
                value = np.log(np.maximum(np.einsum('mk,mkn->mn', prior, d), 1e-30)) @ obs.weights
                for (w, h), score, mix in zip(sets, value, prior):
                    candidates.append({'indices': list(w), 'listener_indices': list(h), 'log_likelihood': float(score),
                        'mixture_weights': mix.tolist()})
        return candidates

    def select(self, candidates, obs, penalty=.08, listener_penalty=None):
        hp = penalty if listener_penalty is None else listener_penalty
        if not all(np.isfinite(v) and v > 0 for v in (penalty, hp)):
            raise ValueError('复杂度惩罚必须为有限正数')
        score = lambda c: c['log_likelihood'] - penalty * len(c['indices']) - hp * len(c['listener_indices'])
        ranked = sorted(candidates, key=score, reverse=True)
        best = ranked[0]
        alternative = next((c for c in ranked if c['indices'] != best['indices']), None)
        status = ('coordinate_ambiguous' if obs.yaw_span_deg < 30 and obs.active_frames else
                  'experimental_world_candidate' if best['indices'] else 'no_stable_world_direction')
        return {'angles': self.angles[best['indices']].tolist(), 'source_count': len(best['indices']),
            'listener_component_count': len(best['listener_indices']),
            'listener_indices': best['listener_indices'],
            'listener_pan_ratios': [self.listener_definitions[i].get('right_left_ratio') for i in best['listener_indices']],
            'listener_components': [self.listener_definitions[i] for i in best['listener_indices']],
            'mixture_weights': best['mixture_weights'], 'penalized_log_likelihood': score(best),
            'world_set_margin_not_probability': score(best) - score(alternative) if alternative else None,
            'yaw_span_deg': obs.yaw_span_deg, 'status': status}

    def refine_foreground(self, obs, result, concentration=.02, penalty=.08, *, min_listener_weight=.5):
        """Condition direction fitting on energy outside the nuisance subspace.

        Selected nuisance pans stay fixed, so the second pass cannot invent a
        new pan to explain the foreground. This is data-dependent weighting,
        not waveform cancellation or a calibrated source-existence probability.
        """
        if not np.isfinite(min_listener_weight) or not 0 <= min_listener_weight <= 1:
            raise ValueError('听者分量权重门限必须在0至1之间')
        indices = result['listener_indices']
        head_weight = sum(result['mixture_weights'][result['source_count']:result['source_count'] + len(indices)])
        if head_weight < min_listener_weight:
            return dict(result, refinement_applied=False, foreground_weight_mass=None, refinement_skip='listener_not_dominant')
        if any(self.listener_definitions[i]['kind'] != 'real_pan' for i in indices):
            # A calibrated spatial template has STFT/reverberation mismatch.
            # Its residual cannot be interpreted as clean foreground energy.
            return dict(result, refinement_applied=False, foreground_weight_mass=None, refinement_skip='listener_transfer_not_known_pan')
        if not indices or not len(obs.weights) or obs.yaw_span_deg < 30:
            return dict(result, refinement_applied=False, foreground_weight_mass=None)
        orthogonal = np.clip(1 - np.max(obs.listener_projection[indices], axis=0), 0, 1)
        weights = obs.weights * orthogonal
        mass = float(weights.sum())
        if mass <= 1e-10:
            return dict(result, refinement_applied=False, foreground_weight_mass=mass)
        weighted = SceneObservation(obs.world_projection, obs.listener_projection, weights / mass, obs.active_frames, obs.yaw_span_deg, obs.point_yaws_deg)
        fits = self.fit_candidates(weighted, concentration, fixed_listener_indices=indices)
        refined = self.select(fits, weighted, penalty)
        support = self.world_pose_support(weighted, refined, concentration)
        unsupported = [s['angle_deg'] for s in support if s['angle_deg'] not in result['angles'] and s['support_span_deg'] < 30]
        if unsupported or (refined['angles'] and weighted.point_yaws_deg is None):
            return dict(result, refinement_applied=False, foreground_weight_mass=mass,
                        refinement_skip='new_world_direction_lacks_pose_support', status='coordinate_ambiguous',
                        rejected_world_angles=unsupported, proposed_world_pose_support=support)
        return dict(refined, refinement_applied=True, foreground_weight_mass=mass,
                    original_world_angles=result['angles'], original_listener_weight=head_weight,
                    world_pose_support=support, score_kind='nuisance_orthogonal_weighted_log_likelihood')

    def world_pose_support(self, obs, result, concentration=.02):
        """Posterior responsibility by heading, conditional on the fitted model.

        This is a geometric support diagnostic, not independent evidence that a
        source exists. Each retained heading needs >=15% of that source's mass.
        """
        if obs.point_yaws_deg is None or not result['angles']:
            return []
        e = concentration
        density = lambda p: e * (1 + e) / np.maximum(1 + e - p, 1e-15) ** 2
        world_indices = [int(np.argmin(np.abs((self.angles - angle + 180) % 360 - 180))) for angle in result['angles']]
        d = np.concatenate((density(obs.world_projection[world_indices]),
                            density(obs.listener_projection[result['listener_indices']]), np.ones((1, len(obs.weights)))), axis=0)
        joint = np.asarray(result['mixture_weights'])[:, None] * d
        posterior = joint / np.maximum(joint.sum(axis=0, keepdims=True), 1e-30)
        yaws = np.unique(obs.point_yaws_deg)
        output = []
        for i, angle in enumerate(result['angles']):
            mass = np.array([np.sum(obs.weights[obs.point_yaws_deg == yaw] * posterior[i, obs.point_yaws_deg == yaw]) for yaw in yaws])
            fractions = mass / max(float(mass.sum()), 1e-30)
            retained = yaws[fractions >= .15]
            span = float(np.max(np.abs((retained[:, None] - retained[None] + 180) % 360 - 180))) if len(retained) else 0.
            output.append({'angle_deg': angle, 'headings_deg': yaws.tolist(), 'responsibility_fractions': fractions.tolist(), 'support_span_deg': span})
        return output

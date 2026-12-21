"""GOH-specific pipeline boundary.

This module deliberately contains no MOWAS2 alignment or binding policy.  It
owns only the GOH asset contract and the adapter used while the replacement
GOH skeleton/animation set is still being prepared.  The current adapter
invokes the legacy implementation through dependency injection; when the new
assets arrive, that adapter can be replaced without changing MOWAS2 code.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence


GOH_PIPELINE_ID = "goh_auto_bind"
GOH_PIPELINE_VERSION = 2
GOH_LEGACY_BACKEND = "legacy_compat"
GOH_NEW_BACKEND = "new_skeleton_animation"
GOH_CONTRACT_PROPERTY = "gem2_goh_pipeline_contract"
GOH_SHOULDER_LEVEL_POLICY = "clavicle_head_z_level_preserve_hand_chain"
GOH_SHOULDER_LEVEL_DEFAULT_BONES = (
    "hand1l", "hand2l", "hand_rot1l", "palm1l", "palm2l", "palm3l",
    "hand1r", "hand2r", "hand_rot1r", "palm1r", "palm2r", "palm3r",
)


GOH_NARROW_LOWER_BODY_POLICY = "source_lower_body_v4_full_thigh_radius"
GOH_LEGACY_LOWER_BODY_POLICY = "legacy_body_shape"
GOH_LOWER_BODY_POLICY_PROPERTY = "gem2_goh_lower_body_policy"


def lower_body_shape_policy(route: str, shoulder_mode: str) -> str:
    """Keep GOH narrow hips/leg spacing, allowing independent safe leg girth.

    Leg girth is width-led with 25% depth-change follow. The whole hip-to-knee
    thigh participates; fades are above the hip and below the knee, with a
    separate central groin/ankle lock. Fitted clothing follows skin.
    Hip girth and all lateral spacing remain neutral. Version the policy so
    previously frozen geometry cannot silently keep a legacy lower-body field.
    Bone-length alignment, grounding and ordinary binding are independent.
    MOWAS2 and the other shoulder modes retain their existing slider behavior.
    """
    if (str(route).upper() in {"GOH", "CUSTOM"}
            and str(shoulder_mode).upper() == "SKELETON"):
        return GOH_NARROW_LOWER_BODY_POLICY
    return GOH_LEGACY_LOWER_BODY_POLICY


def _clean_path(value: Any) -> str:
    """Return a stable absolute path, or an empty string for no path."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        text = os.fsdecode(value)
    elif isinstance(value, (str, os.PathLike)):
        text = os.fspath(value)
    else:
        text = str(value)
    text = text.strip()
    if not text:
        return ""
    return os.path.abspath(os.path.expanduser(text))


def _dedupe_paths(values: Optional[Iterable[Any]]) -> tuple[str, ...]:
    if isinstance(values, (str, bytes, os.PathLike)):
        values = (values,)
    seen: set[str] = set()
    result: list[str] = []
    for value in values or ():
        path = _clean_path(value)
        if not path:
            continue
        key = os.path.normcase(path)
        if key in seen:
            continue
        seen.add(key)
        result.append(path)
    return tuple(result)


def _existing(path: str) -> bool:
    return bool(path) and os.path.isfile(path)


@dataclass(frozen=True)
class GOHPreprocessPlan:
    """Immutable description of the GOH asset contract.

    ``legacy_compat`` remains the only executable backend until the replacement
    skeleton and animation files arrive.  ``new_skeleton_animation`` is already
    represented in the contract so the future implementation has a stable
    handoff point.
    """

    pipeline_id: str = GOH_PIPELINE_ID
    version: int = GOH_PIPELINE_VERSION
    route: str = "GOH"
    source_pmx: str = ""
    target_mdl: str = ""
    future_skeleton: str = ""
    future_animations: tuple[str, ...] = ()
    active_backend: str = GOH_LEGACY_BACKEND
    planned_backend: str = GOH_NEW_BACKEND
    future_status: str = "not_configured"
    missing_assets: tuple[str, ...] = ()

    @property
    def future_ready(self) -> bool:
        return self.future_status == "ready"

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["future_animations"] = list(self.future_animations)
        data["missing_assets"] = list(self.missing_assets)
        return data


def build_preprocess_plan(
    *,
    route: str = "GOH",
    source_pmx: Any = None,
    target_mdl: Any = None,
    future_skeleton: Any = None,
    future_animations: Optional[Sequence[Any]] = None,
    active_backend: str = GOH_LEGACY_BACKEND,
    planned_backend: str = GOH_NEW_BACKEND,
) -> GOHPreprocessPlan:
    """Build a GOH-only asset plan without touching Blender data.

    The future asset fields are optional because the new material set is not
    available yet.  Missing future files are reported in the plan instead of
    silently falling back to MOWAS2 behavior.
    """
    normalized_route = str(route or "").upper()
    if normalized_route != "GOH":
        raise ValueError("GOH preprocessing requires route=GOH")
    backend = str(active_backend or GOH_LEGACY_BACKEND)
    if backend not in {GOH_LEGACY_BACKEND, GOH_NEW_BACKEND}:
        raise ValueError("Unsupported GOH backend: " + backend)
    planned = str(planned_backend or GOH_NEW_BACKEND)
    if planned not in {GOH_LEGACY_BACKEND, GOH_NEW_BACKEND}:
        raise ValueError("Unsupported planned GOH backend: " + planned)

    source = _clean_path(source_pmx)
    target = _clean_path(target_mdl)
    skeleton = _clean_path(future_skeleton)
    animations = _dedupe_paths(future_animations)
    requested_future = bool(skeleton or animations)
    missing: list[str] = []
    if skeleton and not _existing(skeleton):
        missing.append("future_skeleton")
    for index, path in enumerate(animations):
        if not _existing(path):
            missing.append("future_animations[%d]" % index)

    if not requested_future:
        future_status = "not_configured"
    elif missing:
        future_status = "waiting_assets"
    else:
        future_status = "ready"

    return GOHPreprocessPlan(
        source_pmx=source,
        target_mdl=target,
        future_skeleton=skeleton,
        future_animations=animations,
        active_backend=backend,
        planned_backend=planned,
        future_status=future_status,
        missing_assets=tuple(missing),
    )


def _write_scene_contract(scene: Any, plan: GOHPreprocessPlan) -> bool:
    """Persist only a GOH contract marker; never alter mesh or weights."""
    if scene is None:
        return False
    payload = json.dumps(plan.as_dict(), ensure_ascii=True, sort_keys=True)
    try:
        scene[GOH_CONTRACT_PROPERTY] = payload
        return True
    except (AttributeError, KeyError, TypeError, RuntimeError):
        return False


def prepare_scene(
    scene: Any = None,
    *,
    source_pmx: Any = None,
    target_mdl: Any = None,
    future_skeleton: Any = None,
    future_animations: Optional[Sequence[Any]] = None,
    active_backend: str = GOH_LEGACY_BACKEND,
    planned_backend: str = GOH_NEW_BACKEND,
) -> GOHPreprocessPlan:
    """Prepare the GOH contract and mark the scene for later inspection.

    This is intentionally a metadata-only step.  It does not import a PMX,
    build an armature, alter vertex groups, or run an animation.
    """
    plan = build_preprocess_plan(
        route="GOH",
        source_pmx=source_pmx,
        target_mdl=target_mdl,
        future_skeleton=future_skeleton,
        future_animations=future_animations,
        active_backend=active_backend,
        planned_backend=planned_backend,
    )
    _write_scene_contract(scene, plan)
    return plan


def dispatch_legacy_compat(
    legacy_runner: Callable[..., Any],
    *,
    runner_kwargs: Optional[Mapping[str, Any]] = None,
    scene: Any = None,
    source_pmx: Any = None,
    target_mdl: Any = None,
    future_skeleton: Any = None,
    future_animations: Optional[Sequence[Any]] = None,
) -> Any:
    """Run the current GOH compatibility backend behind the GOH boundary.

    ``legacy_runner`` is injected by the caller.  This keeps this module free
    of imports from ``mowas2_pipeline`` and makes the future GOH backend a
    replaceable business component.
    """
    if not callable(legacy_runner):
        raise TypeError("legacy_runner must be callable")
    prepare_scene(
        scene,
        source_pmx=source_pmx,
        target_mdl=target_mdl,
        future_skeleton=future_skeleton,
        future_animations=future_animations,
        active_backend=GOH_LEGACY_BACKEND,
    )
    return legacy_runner(**dict(runner_kwargs or {}))


def dispatch_new_backend(
    new_runner: Callable[..., Any],
    *,
    runner_kwargs: Optional[Mapping[str, Any]] = None,
    scene: Any = None,
    source_pmx: Any = None,
    target_mdl: Any = None,
    future_skeleton: Any = None,
    future_animations: Optional[Sequence[Any]] = None,
) -> Any:
    """Reserved entry point for the new GOH skeleton/animation backend.

    It is intentionally strict: once this entry point is used, both the new
    skeleton and every declared animation must exist.  Until then the current
    GOH route must use :func:`dispatch_legacy_compat`.
    """
    if not callable(new_runner):
        raise TypeError("new_runner must be callable")
    plan = prepare_scene(
        scene,
        source_pmx=source_pmx,
        target_mdl=target_mdl,
        future_skeleton=future_skeleton,
        future_animations=future_animations,
        active_backend=GOH_NEW_BACKEND,
        planned_backend=GOH_NEW_BACKEND,
    )
    if not plan.future_ready:
        missing = ", ".join(plan.missing_assets) or "future skeleton/animations"
        raise RuntimeError("GOH future assets are not ready: " + missing)
    return new_runner(plan=plan, **dict(runner_kwargs or {}))


def _pose_bone(armature: Any, name: str) -> Any:
    """Return a pose bone without importing Blender at module import time."""
    pose = getattr(armature, "pose", None)
    bones = getattr(pose, "bones", None)
    if bones is None:
        return None
    getter = getattr(bones, "get", None)
    if callable(getter):
        bone = getter(name)
        if bone is not None:
            return bone
    try:
        return bones[name]
    except (KeyError, TypeError, IndexError):
        return None


def _update_blender_pose(armature: Any) -> None:
    """Flush a pose change when called from Blender; remain import-safe in tests."""
    try:
        import bpy  # type: ignore
        bpy.context.view_layer.update()
    except Exception:
        # The pure contract tests intentionally run without Blender.
        update_tag = getattr(armature, "update_tag", None)
        if callable(update_tag):
            try:
                update_tag()
            except Exception:
                pass


def _world_matrix(armature: Any, pose_bone: Any) -> Any:
    return armature.matrix_world @ pose_bone.matrix


def _world_head(armature: Any, pose_bone: Any) -> Any:
    return armature.matrix_world @ pose_bone.head


def _matrix_translation_error(a: Any, b: Any) -> float:
    try:
        return float((a.translation - b.translation).length)
    except Exception:
        return 0.0


def _matrix_max_abs_error(a: Any, b: Any) -> float:
    try:
        return max(abs(float(a[row][col] - b[row][col]))
                   for row in range(4) for col in range(4))
    except Exception:
        return 0.0


def apply_new_backend_shoulder_level_compensation(
    armature: Any,
    *,
    left_clavicle: str = "clavicle_left",
    right_clavicle: str = "clavicle_right",
    preserve_bones: Optional[Sequence[str]] = None,
    axis: str = "Z",
    tolerance: float = 1e-5,
) -> dict[str, Any]:
    """Level animated clavicle heads while keeping the hand chain in world pose.

    This levels clavicle ROOTS only, not the visible shoulder contour.
    Keeping hand1 world matrices also keeps their left/right height difference.
    A successful report is not proof that the model has level shoulders.

    This is deliberately a *new GOH backend* primitive.  It is not called by
    the legacy GOH adapter, the MOWAS2 route, or ordinary import/export code.
    The caller invokes it after the animation has been evaluated for the
    current frame.  Because ANM evaluation is frame-driven, the caller should
    repeat it after each frame evaluation rather than keying the correction
    into the source animation.

    Only the two clavicle translations are changed.  The world matrices of
    ``preserve_bones`` are captured before the move and restored afterwards,
    so ``hand1``/``hand2``/``hand_rot1`` and the optional palm chain retain the
    animation's shoulder width and hand placement.  The returned report is
    JSON-friendly and is intended for the backend's regression log.
    """
    if armature is None or not hasattr(armature, "matrix_world"):
        raise TypeError("armature must be a Blender armature object")
    left = _pose_bone(armature, left_clavicle)
    right = _pose_bone(armature, right_clavicle)
    missing_clavicles = [name for name, bone in (
        (left_clavicle, left), (right_clavicle, right)) if bone is None]
    if missing_clavicles:
        raise ValueError("Missing GOH clavicle pose bones: " + ", ".join(missing_clavicles))

    axis = str(axis or "Z").upper()
    if axis not in {"X", "Y", "Z"}:
        raise ValueError("axis must be X, Y, or Z")
    axis_index = {"X": 0, "Y": 1, "Z": 2}[axis]
    try:
        tolerance = max(0.0, float(tolerance))
    except (TypeError, ValueError):
        raise ValueError("tolerance must be a non-negative number")

    preserve_source = (GOH_SHOULDER_LEVEL_DEFAULT_BONES
                       if preserve_bones is None else preserve_bones)
    preserve = tuple(dict.fromkeys(
        str(name) for name in preserve_source if str(name)
    ))
    preserved_before: dict[str, Any] = {}
    missing_preserved: list[str] = []
    for name in preserve:
        bone = _pose_bone(armature, name)
        if bone is None:
            missing_preserved.append(name)
            continue
        preserved_before[name] = _world_matrix(armature, bone).copy()

    before_left = _world_head(armature, left).copy()
    before_right = _world_head(armature, right).copy()
    before_clavicle_matrices = {
        left_clavicle: _world_matrix(armature, left).copy(),
        right_clavicle: _world_matrix(armature, right).copy(),
    }
    before_delta = abs(float(before_left[axis_index] - before_right[axis_index]))
    hand_left = _pose_bone(armature, "hand1l")
    hand_right = _pose_bone(armature, "hand1r")

    def _span() -> Optional[float]:
        if hand_left is None or hand_right is None:
            return None
        return float((_world_head(armature, hand_left)
                      - _world_head(armature, hand_right)).length)

    def _hand1_height_delta() -> Optional[float]:
        if hand_left is None or hand_right is None:
            return None
        return abs(float(_world_head(armature, hand_left)[axis_index]
                         - _world_head(armature, hand_right)[axis_index]))

    span_before = _span()
    hand1_height_before = _hand1_height_delta()
    changed = before_delta > tolerance
    offsets: dict[str, list[float]] = {}
    if changed:
        target = (float(before_left[axis_index]) + float(before_right[axis_index])) * 0.5
        armature_inverse = armature.matrix_world.inverted_safe()
        for name, bone in ((left_clavicle, left), (right_clavicle, right)):
            source_world = before_clavicle_matrices[name]
            target_world = source_world.copy()
            translation = target_world.translation.copy()
            translation[axis_index] = target
            target_world.translation = translation
            bone.matrix = armature_inverse @ target_world
            offsets[name] = [
                float(target_world.translation[index]
                      - source_world.translation[index])
                for index in range(3)
            ]
        _update_blender_pose(armature)

        # Reapply in the declared parent-to-child order.  Restoring every
        # available chain bone makes the function robust to either direct or
        # nested parentage in the replacement skeleton.
        for name in preserve:
            target_world = preserved_before.get(name)
            bone = _pose_bone(armature, name)
            if target_world is None or bone is None:
                continue
            bone.matrix = armature_inverse @ target_world
            _update_blender_pose(armature)

    after_left = _world_head(armature, left).copy()
    after_right = _world_head(armature, right).copy()
    after_delta = abs(float(after_left[axis_index] - after_right[axis_index]))
    span_after = _span()
    max_position_error = 0.0
    max_matrix_error = 0.0
    for name, target_world in preserved_before.items():
        bone = _pose_bone(armature, name)
        if bone is None:
            continue
        actual_world = _world_matrix(armature, bone)
        max_position_error = max(max_position_error,
                                 _matrix_translation_error(actual_world, target_world))
        max_matrix_error = max(max_matrix_error,
                               _matrix_max_abs_error(actual_world, target_world))

    return {
        "policy": GOH_SHOULDER_LEVEL_POLICY,
        "axis": axis,
        "changed": bool(changed),
        "left_clavicle": left_clavicle,
        "right_clavicle": right_clavicle,
        "before_height_delta": before_delta,
        "after_height_delta": after_delta,
        "hand1_span_before": span_before,
        "hand1_span_after": span_after,
        "hand1_height_delta_before": hand1_height_before,
        "hand1_height_delta_after": _hand1_height_delta(),
        "preserved_bones": list(preserved_before),
        "missing_preserved_bones": missing_preserved,
        "max_preserved_position_error": max_position_error,
        "max_preserved_matrix_error": max_matrix_error,
        "translation_offsets": offsets,
    }


def describe_contract(scene: Any) -> Optional[dict[str, Any]]:
    """Read a previously stored GOH contract without importing Blender."""
    if scene is None:
        return None
    try:
        value = scene.get(GOH_CONTRACT_PROPERTY)
    except (AttributeError, TypeError, RuntimeError):
        return None
    if not value:
        return None
    try:
        data = json.loads(str(value))
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


__all__ = [
    "GOH_CONTRACT_PROPERTY",
    "GOH_LEGACY_BACKEND",
    "GOH_NEW_BACKEND",
    "GOH_PIPELINE_ID",
    "GOH_PIPELINE_VERSION",
    "GOHPreprocessPlan",
    "build_preprocess_plan",
    "prepare_scene",
    "dispatch_legacy_compat",
    "dispatch_new_backend",
    "GOH_SHOULDER_LEVEL_POLICY",
    "GOH_SHOULDER_LEVEL_DEFAULT_BONES",
    "apply_new_backend_shoulder_level_compensation",
    "describe_contract",
]

"""Transactional ANM-set preview and object-scoped NLA navigation.

Inspired by the community fix6 workflow; preview ownership, rollback and
restoration are independent of user-authored tracks and unrelated Actions.
"""
import json
import math
import os
import time
import uuid

import bpy
from bpy_extras.io_utils import ImportHelper

from .i18n import _
from .anm_io import import_anm_action, _assign_action

ACTION_OWNER = 'gem2_preview_owner'
TRACK_REGISTRY = 'gem2_preview_track_registry'
GROUP_REGISTRY = 'gem2_preview_group_registry'
_ACTIVE_BATCHES = {}
_TIMER_INTERVAL = 0.05

ANIMATION_TYPES = (
    'walk', 'run', 'sprint', 'jog', 'strafe',
    'idle', 'stand', 'wait', 'rest', 'relax',
    'attack', 'hit', 'punch', 'kick', 'slash', 'stab', 'shoot',
    'die', 'death', 'down', 'damage', 'react', 'flinch',
    'jump', 'fall', 'land', 'vault', 'turn', 'rotate', 'pivot',
    'interact', 'use', 'pick', 'take', 'grab', 'climb',
    'emote', 'pose', 'celebrate', 'taunt', 'laugh', 'cry',
    'talk', 'voice', 'speak', 'listen',
    'sit', 'crouch', 'crawl', 'kneel', 'swim', 'dive', 'wade',
)


def _arm_datablock_alive(arm):
    try:
        return (arm is not None and arm.type == 'ARMATURE'
                and bpy.data.objects.get(arm.name) is arm)
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        return False


def _reap_orphaned_batches():
    """Release modal batches whose armature was deleted during a file edit."""
    for key, batch in tuple(_ACTIVE_BATCHES.items()):
        if getattr(batch, 'done', False):
            _ACTIVE_BATCHES.pop(key, None)
            continue
        if _arm_datablock_alive(getattr(batch, 'arm', None)):
            continue
        try:
            batch.abort()
        except Exception:
            # abort() owns the final map removal; a deleted RNA object can make
            # even its fallback recovery impossible, so force the liveness
            # guard to release the global lock here.
            batch.done = True
            _ACTIVE_BATCHES.pop(key, None)


def _batches_busy():
    _reap_orphaned_batches()
    return bool(_ACTIVE_BATCHES)


def _require_active_scene(arm, scene):
    """Guard animation state snapshots against cross-scene context drift."""
    if scene is None or scene is not bpy.context.scene:
        raise ValueError(_('preview.err.scene'))
    try:
        linked = any(candidate is arm for candidate in scene.objects)
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        linked = False
    if not linked:
        raise ValueError(_('preview.err.scene'))
    return scene


def _pose_state(arm):
    return {b.name: {'mode': b.rotation_mode, 'loc': list(b.location),
                     'quat': list(b.rotation_quaternion),
                     'euler': list(b.rotation_euler),
                     'axis': list(b.rotation_axis_angle), 'scale': list(b.scale)}
            for b in arm.pose.bones}


def _restore_pose(arm, pose):
    for name, values in pose.items():
        bone = arm.pose.bones.get(name)
        if bone is None:
            continue
        bone.rotation_mode = values['mode']
        bone.location = values['loc']
        bone.rotation_quaternion = values['quat']
        bone.rotation_euler = values['euler']
        bone.rotation_axis_angle = values['axis']
        bone.scale = values['scale']


class AnimationSnapshot:
    def __init__(self, arm, scene, include_object=False):
        scene = _require_active_scene(arm, scene)
        ad = arm.animation_data
        self.had_data = ad is not None
        self.action = ad.action if ad else None
        self.slot = getattr(ad, 'action_slot', None) if ad else None
        self.settings = {name: getattr(ad, name) for name in
                         ('use_nla', 'action_blend_type', 'action_influence')} if ad else {'use_nla': False}
        self.pose = _pose_state(arm)
        self.native_preview_orientation = arm.get('gem2_anm_preview_orientation_bones_json')
        self.object_pose = ({'rotation_mode': arm.rotation_mode, **{
            name: tuple(getattr(arm, name)) for name in
            ('location', 'rotation_euler', 'rotation_quaternion', 'rotation_axis_angle',
             'scale', 'delta_location', 'delta_rotation_euler',
             'delta_rotation_quaternion', 'delta_scale')}} if include_object else {})
        self.timeline = (scene.frame_start, scene.frame_end, scene.frame_current,
                         scene.frame_subframe)

    def restore(self, arm, scene):
        scene = _require_active_scene(arm, scene)
        # A failed importer or an external operator can clear animation data
        # after the snapshot was taken.  Recreate the data block before
        # restoring an originally animated armature; otherwise the old Action
        # and its slot are silently lost and the rollback only restores pose
        # values.  ``had_data`` is deliberately kept separate from
        # ``self.action`` because an existing data block may have had no
        # active Action but still carried NLA/drivers/settings.
        if self.had_data and arm.animation_data is None:
            arm.animation_data_create()
        if arm.animation_data is not None:
            _assign_action(arm.animation_data, self.action)
            if self.action and self.slot:
                arm.animation_data.action_slot = self.slot
            for name, value in self.settings.items():
                setattr(arm.animation_data, name, value)
        _restore_pose(arm, self.pose)
        self.restore_native_preview(arm)
        scene.frame_start, scene.frame_end = self.timeline[:2]
        scene.frame_set(self.timeline[2], subframe=self.timeline[3])
        # frame_set may evaluate the old Action; preserve the exact starting pose.
        _restore_pose(arm, self.pose)
        for name, value in self.object_pose.items():
            setattr(arm, name, value)
        bpy.context.view_layer.update()
        if not self.had_data and arm.animation_data is not None:
            arm.animation_data_clear()

    def restore_native_preview(self, arm):
        key = 'gem2_anm_preview_orientation_bones_json'
        if self.native_preview_orientation is None:
            if key in arm:
                del arm[key]
        else:
            arm[key] = self.native_preview_orientation


def _restore_snapshot_without_active_scene(snapshot, arm, scene):
    """Restore data-only animation state after the UI scene was changed.

    Blender operators and ``frame_set`` require the owning scene to be active,
    but an interrupted modal import still needs to release its temporary
    Action.  This fallback restores the RNA values directly and leaves
    context-dependent evaluation to the next depsgraph update.
    """
    if not _arm_datablock_alive(arm):
        return
    try:
        if snapshot.had_data and arm.animation_data is None:
            arm.animation_data_create()
        if arm.animation_data is not None:
            _assign_action(arm.animation_data, snapshot.action)
            if snapshot.action is not None and snapshot.slot is not None:
                arm.animation_data.action_slot = snapshot.slot
            for name, value in snapshot.settings.items():
                setattr(arm.animation_data, name, value)
        _restore_pose(arm, snapshot.pose)
        snapshot.restore_native_preview(arm)
        for name, value in snapshot.object_pose.items():
            setattr(arm, name, value)
        if scene is not None:
            scene.frame_start, scene.frame_end = snapshot.timeline[:2]
            scene.frame_current = snapshot.timeline[2]
            scene.frame_subframe = snapshot.timeline[3]
        if not snapshot.had_data and arm.animation_data is not None:
            arm.animation_data_clear()
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        raise


def _remove_batch_actions(batch):
    """Remove only Actions owned by an interrupted preview batch."""
    # The preview owner survives replacements, so it also labels older saved
    # Actions and the currently playing track.  Only an Action returned by
    # this batch's importer may be discarded during its rollback.
    candidates = set(batch.created_actions)
    candidates.update(action for action, _slot, _length in batch.records
                      if action is not None)
    for action in candidates:
        if action is None or action in batch.actions_at_start:
            continue
        try:
            if action.users == int(action.use_fake_user):
                bpy.data.actions.remove(action)
            elif action.get(ACTION_OWNER) == batch.owner:
                # Another object may have deliberately retained a staged
                # Action.  Keep its fake user and remove the aborted owner's
                # preview-only marker, not the external user's datablock.
                del action[ACTION_OWNER]
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            pass


def preview_track(arm, strict=False):
    state = arm.gem2_preview_state
    if not state.active:
        return None
    ad = arm.animation_data
    matches = [t for t in ad.nla_tracks if t.name == state.track_name] if ad else []
    track = matches[0] if len(matches) == 1 else None
    if (track is None or not state.owner or any(s.type != 'CLIP' or s.action is None or
                            s.action.get(ACTION_OWNER) != state.owner
                            for s in track.strips)):
        if strict:
            raise ValueError(_('preview.err.changed_track'))
        return None
    return track


def _check_arm(arm):
    if arm is None or arm.type != 'ARMATURE' or arm.mode == 'EDIT':
        raise ValueError(_('preview.err.armature'))
    if arm.library or arm.override_library:
        raise ValueError(_('preview.err.local'))
    ad = arm.animation_data
    if ad and ad.use_tweak_mode:
        raise ValueError(_('preview.err.tweak'))
    if ad and any(track.is_solo for track in ad.nla_tracks):
        raise ValueError(_('preview.err.solo'))
    if arm.data.pose_position != 'POSE':
        raise ValueError(_('preview.err.rest'))


def _save_origin(arm, scene, snapshot):
    state = arm.gem2_preview_state
    state.original_action = snapshot.action
    state.original_slot = snapshot.slot.identifier if snapshot.slot else ''
    state.original_pose = json.dumps(snapshot.pose, separators=(',', ':'))
    state.original_settings = json.dumps(snapshot.settings)
    state.had_animation_data = snapshot.had_data
    state.original_scene = scene
    state.original_timeline = json.dumps(snapshot.timeline)


def refresh_clips(arm):
    state = arm.gem2_preview_state
    state.clips.clear()
    track = preview_track(arm)
    if track is not None:
        grouped = _grouped_clip_keys(arm)
        for strip in sorted(track.strips, key=lambda s: s.frame_start):
            if strip.mute and (strip.action, strip.action_slot_handle) in grouped:
                continue
            item = state.clips.add()
            item.strip_name = strip.name
            item.action = strip.action
            item.frame_start = math.floor(strip.frame_start)
    state.clip_index = 0 if state.clips else -1
    return len(state.clips)


def _clip_animation_type(name):
    stem, separator, suffix = name.rpartition('.')
    if separator and len(suffix) >= 3 and suffix.isdecimal():
        name = stem
    parts = name.casefold().split('_')
    if parts and parts[0].isdigit():
        parts.pop(0)
    if parts and parts[0] == 'anim':
        parts.pop(0)
    return parts[0] if parts and parts[0] in ANIMATION_TYPES else None


def _track_registry(arm, key=TRACK_REGISTRY):
    try:
        data = json.loads(arm.get(key, '{}'))
    except (TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _grouped_clip_keys(arm):
    """Identify saved copies by exact track ownership and Action/slot identity."""
    ad = arm.animation_data
    if ad is None:
        return set()
    owner = arm.gem2_preview_state.owner
    registry = _track_registry(arm, GROUP_REGISTRY)
    result = set()
    for track in ad.nla_tracks:
        if (not owner or registry.get(track.name) != owner or not track.strips
                or any(s.type != 'CLIP' or s.action is None
                       or s.action.get(ACTION_OWNER) != owner for s in track.strips)):
            continue
        result.update((s.action, s.action_slot_handle) for s in track.strips)
    return result


def _check_saved_groups(arm):
    owner = arm.gem2_preview_state.owner
    ad = arm.animation_data
    groups = _track_registry(arm, GROUP_REGISTRY)
    missing = False
    for name, marker in groups.items():
        if marker != owner:
            continue
        matches = [track for track in ad.nla_tracks if track.name == name]
        if not matches:
            missing = True
        elif (len(matches) != 1 or any(s.type != 'CLIP' or s.action is None or
                 s.action.get(ACTION_OWNER) != owner for s in matches[0].strips)):
            raise ValueError(_('preview.grouping.changed_saved'))
    previews = _track_registry(arm)
    if missing and any(track.name not in groups and track.name not in previews
                       and track.strips and any(s.action is not None and
                           s.action.get(ACTION_OWNER) == owner for s in track.strips)
                       for track in ad.nla_tracks):
        raise ValueError(_('preview.grouping.changed_saved'))


def _unique_track_name(ad, base):
    # NlaTrack.name assignment does not enforce Blender ID-style uniqueness.
    names = {track.name for track in ad.nla_tracks}
    name, suffix = base, 1
    while name in names:
        name = '{}.{:03d}'.format(base, suffix)
        suffix += 1
    return name


def _copy_preview_strip(track, source):
    if (source.modifiers or source.fcurves
            or source.use_animated_time or source.use_animated_influence
            or source.use_auto_blend or source.extrapolation != 'NOTHING'
            or source.use_reverse or abs(source.scale - 1.0) > 1e-6
            or abs(source.repeat - 1.0) > 1e-6):
        raise ValueError(_('preview.grouping.unsupported', name=source.name))
    duplicate = track.strips.new(source.name, math.floor(source.frame_start),
                                 source.action)
    duplicate.action_slot = source.action_slot
    duplicate.action_frame_start = source.action_frame_start
    duplicate.action_frame_end = source.action_frame_end
    duplicate.frame_start = source.frame_start
    duplicate.frame_end = source.frame_end
    duplicate.blend_type = source.blend_type
    duplicate.extrapolation = source.extrapolation
    duplicate.use_auto_blend = False
    duplicate.blend_in = source.blend_in
    duplicate.blend_out = source.blend_out
    duplicate.influence = source.influence
    duplicate.use_sync_length = source.use_sync_length
    if (duplicate.action_slot != source.action_slot
            or abs(duplicate.action_frame_start - source.action_frame_start) > 1e-5
            or abs(duplicate.action_frame_end - source.action_frame_end) > 1e-5
            or abs(duplicate.scale - source.scale) > 1e-5
            or abs(duplicate.frame_start - source.frame_start) > 1e-5
            or abs(duplicate.frame_end - source.frame_end) > 1e-5):
        raise RuntimeError(_('preview.grouping.copy_failed', name=source.name))
    return duplicate


def group_preview_clips_by_type(arm):
    _check_arm(arm)
    if _batches_busy():
        raise ValueError(_('preview.err.busy'))
    track = preview_track(arm, strict=True)
    if track is None:
        raise ValueError(_('preview.err.no_preview'))
    if arm.animation_data.action is not None:
        raise ValueError(_('preview.err.new_action'))
    _check_saved_groups(arm)
    grouped = {}
    saved = _grouped_clip_keys(arm)
    for strip in track.strips:
        if not strip.mute and (strip.action, strip.action_slot_handle) in saved:
            raise ValueError(_('preview.grouping.backup_active', name=strip.name))
        category = _clip_animation_type(strip.name) if not strip.mute else None
        if category:
            grouped.setdefault(category, []).append(strip)
    if not grouped:
        return {'grouped': {}, 'moved': 0, 'created_tracks': 0,
                'ungrouped': sum(not (s.mute and (s.action, s.action_slot_handle) in saved)
                                 for s in track.strips)}

    ad = arm.animation_data
    state = arm.gem2_preview_state
    original_mutes = [(strip, strip.mute) for strips in grouped.values()
                      for strip in strips]
    old_clips = [(item.strip_name, item.action, item.frame_start)
                 for item in state.clips]
    old_index = state.clip_index
    previous_groups = arm.get(GROUP_REGISTRY)
    created = []
    try:
        previous_track = track
        for category, strips in sorted(grouped.items()):
            destination = ad.nla_tracks.new(prev=previous_track)
            created.append(destination)
            previous_track = destination
            destination.name = _unique_track_name(ad, 'GEM2_Group_' + category)
            destination.mute = True
            for strip in strips:
                _copy_preview_strip(destination, strip)
        # Retain muted originals for End Preview and transaction rollback.
        for strip, _was_muted in original_mutes:
            strip.mute = True
        for destination in created:
            destination.mute = track.mute
        registry = _track_registry(arm, GROUP_REGISTRY)
        registry.update({destination.name: state.owner for destination in created})
        arm[GROUP_REGISTRY] = json.dumps(registry)
        refresh_clips(arm)
    except Exception:
        for strip, was_muted in original_mutes:
            strip.mute = was_muted
        for destination in reversed(created):
            ad.nla_tracks.remove(destination)
        if previous_groups is None:
            if GROUP_REGISTRY in arm:
                del arm[GROUP_REGISTRY]
        else:
            arm[GROUP_REGISTRY] = previous_groups
        state.clips.clear()
        for name, action, start in old_clips:
            item = state.clips.add()
            item.strip_name, item.action, item.frame_start = name, action, start
        state.clip_index = old_index
        raise
    return {'grouped': {kind: len(strips) for kind, strips in grouped.items()},
            'moved': len(original_mutes), 'created_tracks': len(created),
            'ungrouped': len(state.clips)}


def _recoverable_preview_tracks(arm):
    state = arm.gem2_preview_state
    ad = arm.animation_data
    if ad is None:
        return []
    registry = _track_registry(arm)
    group_registry = _track_registry(arm, GROUP_REGISTRY)
    tracked = set(registry) | ({state.track_name} if state.track_name else set())
    if any(sum(track.name == name for track in ad.nla_tracks) > 1 for name in tracked):
        raise ValueError(_('preview.err.changed_track'))
    missing = set(registry) - {track.name for track in ad.nla_tracks}
    owners = {registry[name] for name in missing if isinstance(registry[name], str)}
    if state.owner and state.track_name not in ad.nla_tracks:
        owners.add(state.owner)
    for track in ad.nla_tracks:
        if (track.name not in registry and track.name not in group_registry
                and track.strips and all(strip.action is not None and
                    strip.action.get(ACTION_OWNER) in owners for strip in track.strips)):
            raise ValueError(_('preview.cleanup.renamed'))
    result = []
    for track in ad.nla_tracks:
        marker = registry.get(track.name)
        legacy = (not marker and state.owner and
                  track.name == state.track_name and bool(track.strips))
        if not marker and not legacy:
            continue
        owner = marker or state.owner
        if (not isinstance(owner, str) or not owner
                or any(strip.type != 'CLIP' or strip.action is None
                       or strip.action.get(ACTION_OWNER) != owner
                       for strip in track.strips)):
            raise ValueError(_('preview.err.changed_track'))
        result.append(track)
    return result


def cleanup_stale_preview(arm):
    if arm is None or arm.type != 'ARMATURE' or arm.library or arm.override_library:
        raise ValueError(_('preview.err.local'))
    # This helper is also called directly by scripts, where there is no
    # operator poll to establish the owning scene.  NLA data is shared by the
    # object, but the final depsgraph update is view-layer scoped; accepting an
    # armature from an inactive scene can therefore clean its tracks while
    # updating an unrelated scene.  Match the guard used by AnimationSnapshot
    # and the ANM importer before mutating anything.
    _require_active_scene(arm, getattr(bpy.context, 'scene', None))
    if _batches_busy():
        raise ValueError(_('preview.err.busy'))
    ad = arm.animation_data
    if ad and ad.use_tweak_mode:
        raise ValueError(_('preview.err.tweak'))
    tracks = _recoverable_preview_tracks(arm)
    state = arm.gem2_preview_state
    actions = {strip.action for track in tracks for strip in track.strips}
    if state.original_action is not None:
        actions.add(state.original_action)
    for track in tracks:
        ad.nla_tracks.remove(track)
    if TRACK_REGISTRY in arm:
        del arm[TRACK_REGISTRY]
    state.clips.clear()
    state.clip_index = -1
    state.active = False
    state.owner = state.track_name = ''
    state.original_action = None
    state.original_slot = ''
    state.original_scene = None
    state.original_pose = state.original_settings = state.original_timeline = ''
    state.had_animation_data = False
    state.preview_start = state.preview_end = 0
    # Releasing the restore record must not orphan the user's original Action.
    for action in actions:
        if action.users == 0:
            action.use_fake_user = True
    bpy.context.view_layer.update()
    return len(tracks)


class PreviewBatch:
    """Bake off-track first. Cancel/error restores the complete pre-batch state."""
    def __init__(self, arm, scene, paths, gap=10, replace=True):
        _check_arm(arm)
        if _batches_busy():
            raise ValueError(_('preview.err.busy'))
        if not paths:
            raise ValueError(_('anm.err.no_file'))
        state = arm.gem2_preview_state
        if (not state.active and (state.owner or state.track_name or state.clips
                                  or _track_registry(arm))):
            raise ValueError(_('preview.cleanup.required'))
        if state.active and state.original_scene != scene:
            raise ValueError(_('preview.err.scene'))
        self.arm, self.scene = arm, scene
        self.paths = [os.path.abspath(path) for path in paths]
        self.gap = max(0, int(gap))
        self.replace = bool(replace)
        self.existing = preview_track(arm, strict=True)
        self.snapshot = AnimationSnapshot(arm, scene)
        self.owner = arm.gem2_preview_state.owner or uuid.uuid4().hex
        self.actions_at_start = set(bpy.data.actions)
        self.created_actions = set()
        self.records = []
        self.done = False
        self.key = arm.as_pointer()
        _ACTIVE_BATCHES[self.key] = self

    def step(self):
        if self.done or len(self.records) >= len(self.paths):
            return False
        path = self.paths[len(self.records)]
        action = None
        try:
            anm, action = import_anm_action(self.arm, path)
            # Track the returned datablock before reading the slot or tagging
            # it: a failure in either step must still clean this new Action.
            self.created_actions.add(action)
            action[ACTION_OWNER] = self.owner
            slot = self.arm.animation_data.action_slot
            self.records.append((action, slot, max(1, anm.frame_max)))
            # Restoration is part of the step's transaction. Doing it in a
            # finally outside this error handler leaked the imported Actions
            # and busy marker when a direct caller's restore failed.
            self.snapshot.restore(self.arm, self.scene)
            return len(self.records) < len(self.paths)
        except Exception as error:
            self.abort()
            raise ValueError(_('preview.import.file_failed', path=path,
                               error=str(error))) from error

    def abort(self):
        if self.done:
            return
        restore_error = None
        fallback_error = None
        try:
            try:
                self.snapshot.restore(self.arm, self.scene)
            except Exception as error:
                # A modal operator can be cancelled after the user switches
                # scenes.  The strict context guard must still be preserved,
                # but temporary animation data can be restored directly.
                restore_error = error
                try:
                    _restore_snapshot_without_active_scene(
                        self.snapshot, self.arm, self.scene)
                except Exception as recovery_error:
                    fallback_error = recovery_error
        finally:
            _remove_batch_actions(self)
            self.done = True
            _ACTIVE_BATCHES.pop(self.key, None)
        if fallback_error is not None:
            raise fallback_error from restore_error
        if restore_error is not None and not _arm_datablock_alive(self.arm):
            # Deleted armatures cannot carry any recoverable UI state.  Their
            # owned Actions were still removed above, so do not make a scene
            # switch look like a recovery failure.
            return

    def commit(self):
        if self.done or len(self.records) != len(self.paths):
            raise ValueError(_('preview.err.incomplete'))
        arm, scene = self.arm, self.scene
        state = arm.gem2_preview_state
        track = None
        created_track = False
        new_strips = []
        previous_registry = arm.get(TRACK_REGISTRY)
        previous_state = {name: getattr(state, name) for name in
                          ('active', 'owner', 'track_name', 'original_action',
                           'original_slot', 'original_pose', 'original_settings',
                           'had_animation_data', 'original_scene', 'original_timeline',
                           'preview_start', 'preview_end')}
        try:
            _check_arm(arm)
            # Reject rename/replacement of the original track during a modal batch.
            if preview_track(arm, strict=True) != self.existing:
                raise ValueError(_('preview.err.changed_track'))
            arm.animation_data_create()
            ad = arm.animation_data
            if self.existing is not None and not self.replace:
                track = self.existing
                cursor = math.floor(max((s.frame_end for s in track.strips), default=-1)) + 1 + self.gap
            else:
                track = ad.nla_tracks.new(prev=ad.nla_tracks[-1] if ad.nla_tracks else None)
                created_track = True
                track.name = _unique_track_name(ad, 'GEM2_Preview_' + uuid.uuid4().hex[:8])
                cursor = 0
            registry = _track_registry(arm)
            registry[track.name] = self.owner
            arm[TRACK_REGISTRY] = json.dumps(registry)
            end = cursor + sum(length for _a, _s, length in self.records)
            end += (len(self.records) - 1) * (self.gap + 1)
            if end > scene.bl_rna.properties['frame_end'].hard_max:
                raise ValueError(_('preview.err.range'))
            for action, slot, length in self.records:
                strip = track.strips.new(action.name, cursor, action)
                new_strips.append(strip)
                strip.action_slot = slot
                strip.action_frame_start = 0
                strip.action_frame_end = length
                strip.frame_start = cursor
                strip.frame_end = cursor + length
                strip.blend_type = 'REPLACE'
                strip.extrapolation = 'NOTHING'
                strip.use_auto_blend = False
                strip.blend_in = strip.blend_out = 0
                cursor = math.floor(strip.frame_end) + 1 + self.gap
            if not state.active:
                _save_origin(arm, scene, self.snapshot)
            state.owner = self.owner
            state.track_name = track.name
            state.active = True
            ad.action = None
            ad.use_nla = True
            for bone in arm.pose.bones:
                bone.rotation_mode = 'QUATERNION'
            start = math.floor(min(s.frame_start for s in track.strips))
            end = math.ceil(max(s.frame_end for s in track.strips))
            scene.frame_start, scene.frame_end = start, max(start + 1, end)
            state.preview_start, state.preview_end = scene.frame_start, scene.frame_end
            scene.frame_set(math.floor(new_strips[0].frame_start))
            refresh_clips(arm)
            # Last mutation: discard the old preview only after the new one is ready.
            if self.existing is not None and self.replace:
                registry = _track_registry(arm)
                registry.pop(self.existing.name, None)
                arm[TRACK_REGISTRY] = json.dumps(registry)
                ad.nla_tracks.remove(self.existing)
            self.done = True
            _ACTIVE_BATCHES.pop(self.key, None)
            return len(self.records)
        except Exception:
            try:
                if previous_registry is None:
                    if TRACK_REGISTRY in arm:
                        del arm[TRACK_REGISTRY]
                else:
                    arm[TRACK_REGISTRY] = previous_registry
                if track is not None:
                    if created_track:
                        arm.animation_data.nla_tracks.remove(track)
                    else:
                        for strip in reversed(new_strips):
                            track.strips.remove(strip)
                for name, value in previous_state.items():
                    setattr(state, name, value)
                refresh_clips(arm)
            finally:
                # Even a damaged arm or UI context must release the global
                # batch lock and the imported Actions.
                self.abort()
            raise


def _restore_record(state):
    try:
        pose = json.loads(state.original_pose)
        settings = json.loads(state.original_settings)
        timeline = json.loads(state.original_timeline)
        if not isinstance(pose, dict) or not isinstance(settings, dict):
            raise ValueError('invalid restore dictionaries')
        if set(settings) - {'use_nla', 'action_blend_type', 'action_influence'}:
            raise ValueError('unexpected animation settings')
        if 'use_nla' in settings and not isinstance(settings['use_nla'], bool):
            raise ValueError('invalid NLA setting')
        if ('action_blend_type' in settings and settings['action_blend_type'] not in
                bpy.types.AnimData.bl_rna.properties['action_blend_type'].enum_items.keys()):
            raise ValueError('invalid blend mode')
        if 'action_influence' in settings and not 0 <= settings['action_influence'] <= 1:
            raise ValueError('invalid influence')
        for values in pose.values():
            if values['mode'] not in bpy.types.PoseBone.bl_rna.properties['rotation_mode'].enum_items.keys():
                raise ValueError('invalid rotation mode')
            for key, length in (('loc', 3), ('quat', 4), ('euler', 3), ('axis', 4), ('scale', 3)):
                if len(values[key]) != length or not all(math.isfinite(v) for v in values[key]):
                    raise ValueError('invalid pose vector')
        if (len(timeline) != 4 or not all(math.isfinite(v) for v in timeline)
                or any(int(v) != v for v in timeline[:3])
                or timeline[0] > timeline[1] or not 0 <= timeline[3] < 1):
            raise ValueError('invalid timeline')
        for value, field in zip(timeline[:3], ('frame_start', 'frame_end', 'frame_current')):
            prop = bpy.types.Scene.bl_rna.properties[field]
            if not prop.hard_min <= value <= prop.hard_max:
                raise ValueError('timeline out of range')
        if not state.had_animation_data:
            settings.setdefault('use_nla', False)
        return pose, settings, timeline
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(_('preview.err.restore_record')) from error


def end_preview(arm, purge=False):
    _check_arm(arm)
    if _batches_busy():
        raise ValueError(_('preview.err.busy'))
    state = arm.gem2_preview_state
    if not state.active:
        raise ValueError(_('preview.err.no_preview'))
    track = preview_track(arm, strict=True)
    ad = arm.animation_data
    if ad.action is not None:
        raise ValueError(_('preview.err.new_action'))
    pose, settings, timeline = _restore_record(state)
    action = state.original_action
    slot = next((s for s in action.slots if s.identifier == state.original_slot), None) if action else None
    if action and state.original_slot and (slot is None or slot.target_id_type != 'OBJECT'):
        raise ValueError(_('preview.err.original_slot'))
    actions = {strip.action for strip in track.strips}
    scene = state.original_scene
    other_preview = scene and any(obj != arm and obj.type == 'ARMATURE' and
                                  obj.gem2_preview_state.active for obj in scene.objects)
    rollback = AnimationSnapshot(arm, scene or bpy.context.scene)
    previous_registry = arm.get(TRACK_REGISTRY)
    try:
        _assign_action(ad, action)
        if slot is not None:
            ad.action_slot = slot
        for name, value in settings.items():
            setattr(ad, name, value)
        _restore_pose(arm, pose)
        if (scene and not other_preview and
                (scene.frame_start, scene.frame_end) == (state.preview_start, state.preview_end)):
            scene.frame_start, scene.frame_end = timeline[:2]
            scene.frame_set(timeline[2], subframe=timeline[3])
        _restore_pose(arm, pose)
        registry = _track_registry(arm)
        registry.pop(state.track_name, None)
        if registry:
            arm[TRACK_REGISTRY] = json.dumps(registry)
        elif TRACK_REGISTRY in arm:
            del arm[TRACK_REGISTRY]
        # Do not discard the only recoverable preview until restoration succeeds.
        ad.nla_tracks.remove(track)
    except Exception:
        if previous_registry is not None:
            arm[TRACK_REGISTRY] = previous_registry
        elif TRACK_REGISTRY in arm:
            del arm[TRACK_REGISTRY]
        rollback.restore(arm, scene or bpy.context.scene)
        raise
    # UI clip pointers are real Action users; release only this list first.
    state.clips.clear()
    purged = 0
    for candidate in actions:
        if (purge and candidate != action and candidate.get(ACTION_OWNER) == state.owner
                and candidate.users == int(candidate.use_fake_user)):
            bpy.data.actions.remove(candidate)
            purged += 1
    had_data = state.had_animation_data
    state.original_action = None
    state.original_scene = None
    state.active = False
    state.owner = state.track_name = ''
    state.original_slot = ''
    state.had_animation_data = False
    state.preview_start = state.preview_end = 0
    state.original_pose = state.original_settings = state.original_timeline = ''
    state.clips.clear()
    state.clip_index = -1
    if not had_data and not ad.action and not ad.nla_tracks and not ad.drivers:
        arm.animation_data_clear()
    bpy.context.view_layer.update()
    return purged


class GEM2_PreviewClip(bpy.types.PropertyGroup):
    strip_name: bpy.props.StringProperty()
    action: bpy.props.PointerProperty(type=bpy.types.Action)
    frame_start: bpy.props.IntProperty()


class GEM2_PreviewState(bpy.types.PropertyGroup):
    active: bpy.props.BoolProperty(default=False)
    owner: bpy.props.StringProperty()
    track_name: bpy.props.StringProperty()
    original_action: bpy.props.PointerProperty(type=bpy.types.Action)
    original_slot: bpy.props.StringProperty()
    original_pose: bpy.props.StringProperty()
    original_settings: bpy.props.StringProperty()
    original_scene: bpy.props.PointerProperty(type=bpy.types.Scene)
    original_timeline: bpy.props.StringProperty()
    had_animation_data: bpy.props.BoolProperty()
    preview_start: bpy.props.IntProperty()
    preview_end: bpy.props.IntProperty()
    clips: bpy.props.CollectionProperty(type=GEM2_PreviewClip)
    clip_index: bpy.props.IntProperty(default=-1)


def resolve_preview_paths(directory='', filepath='', filenames=(), recursive=False):
    """Resolve file-picker selections, or enumerate a confirmed folder.

    Blender supplies files=[''] and filepath=directory when a user confirms
    the current directory without highlighting any file. Never parse that
    directory as an ANM. Explicit file selections take precedence over a scan.
    """
    def absolute(path):
        return os.path.abspath(bpy.path.abspath(os.fspath(path)))

    paths = {}

    def add_file(path):
        path = absolute(path)
        if not os.path.isfile(path) or os.path.splitext(path)[1].casefold() != '.anm':
            raise ValueError(_('preview.folder.invalid_file', path=path))
        paths.setdefault(os.path.normcase(os.path.realpath(path)), path)

    def scan(folder):
        folder = absolute(folder)
        if not os.path.isdir(folder):
            raise ValueError(_('preview.folder.missing', path=folder))
        found = False
        if recursive:
            visited = set()
            def raise_walk_error(error):
                raise error
            for current, dirs, files in os.walk(folder, followlinks=False, onerror=raise_walk_error):
                identity = os.path.normcase(os.path.realpath(current))
                if identity in visited:
                    dirs[:] = []
                    continue
                visited.add(identity)
                dirs[:] = [name for name in dirs if not os.path.islink(os.path.join(current, name))]
                for name in files:
                    if os.path.splitext(name)[1].casefold() == '.anm':
                        add_file(os.path.join(current, name))
                        found = True
        else:
            with os.scandir(folder) as entries:
                for entry in entries:
                    if entry.is_file() and os.path.splitext(entry.name)[1].casefold() == '.anm':
                        add_file(entry.path)
                        found = True
        if not found:
            raise ValueError(_('preview.folder.empty', path=folder))

    names = [os.fspath(name) for name in filenames if name]
    if names:
        base = absolute(directory) if directory else os.path.dirname(absolute(filepath)) if filepath else ''
        for name in names:
            if not os.path.isabs(name) and not base:
                raise ValueError(_('preview.folder.missing', path=directory))
            candidate = absolute(os.path.join(base, name))
            if os.path.isdir(candidate):
                scan(candidate)
            else:
                add_file(candidate)
    elif filepath and os.path.isfile(absolute(filepath)):
        add_file(filepath)
    elif filepath and os.path.isdir(absolute(filepath)):
        scan(filepath)
    elif filepath and os.path.splitext(filepath)[1].casefold() == '.anm':
        # A specifically typed missing .anm must not silently import its folder.
        add_file(filepath)
    elif directory:
        scan(directory)
    else:
        raise ValueError(_('anm.err.no_file'))
    return sorted(paths.values(), key=lambda path: (path.casefold(), path))


class ImportGEM2ANMSet(bpy.types.Operator, ImportHelper):
    bl_idname = 'import_scene.gem2anm_set'
    bl_label = _('preview.import.label')
    bl_description = _('preview.import.desc')
    bl_options = {'UNDO'}
    filter_glob: bpy.props.StringProperty(default='*.anm', options={'HIDDEN'})
    files: bpy.props.CollectionProperty(type=bpy.types.OperatorFileListElement,
                                       options={'HIDDEN', 'SKIP_SAVE'})
    directory: bpy.props.StringProperty(subtype='DIR_PATH', options={'HIDDEN', 'SKIP_SAVE'})
    include_subdirectories: bpy.props.BoolProperty(
        name=_('preview.folder.recursive'), description=_('preview.folder.recursive.desc'),
        default=False)
    gap_frames: bpy.props.IntProperty(name=_('preview.gap'), default=10, min=0, max=250)
    replace_track: bpy.props.BoolProperty(name=_('preview.replace'),
                                         description=_('preview.replace.desc'), default=True)

    @classmethod
    def poll(cls, context):
        return (not _batches_busy() and context.object is not None
                and context.object.type == 'ARMATURE' and context.object.mode != 'EDIT')

    def invoke(self, context, event):
        # The file picker can call cancel() before execute() has run.
        self._batch = None
        self._timer = None
        self._window_manager = context.window_manager
        self._workspace = context.workspace
        # Do not carry a previous filename into a new folder confirmation.
        self.filepath = ''
        self.files.clear()
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def draw(self, context):
        self.layout.label(text=_('preview.folder.hint'))
        self.layout.label(text=_('preview.folder.selected_hint'))
        self.layout.prop(self, 'include_subdirectories')
        self.layout.prop(self, 'gap_frames')
        self.layout.prop(self, 'replace_track')

    def execute(self, context):
        self._batch = None
        self._timer = None
        self._next_tick = 0.0
        try:
            paths = resolve_preview_paths(
                self.directory, self.filepath, (f.name for f in self.files),
                recursive=self.include_subdirectories)
            self._batch = PreviewBatch(context.object, context.scene, paths,
                                       self.gap_frames, self.replace_track)
            self._batch.operator = self
            self._window_manager = context.window_manager
            self._workspace = context.workspace
            if bpy.app.background:
                while self._batch.step():
                    pass
                count = self._batch.commit()
                self.report({'INFO'}, _('preview.import.done', count=count))
                return {'FINISHED'}
            context.window_manager.progress_begin(0, len(paths))
            self._next_tick = time.monotonic() + _TIMER_INTERVAL
            self._timer = context.window_manager.event_timer_add(_TIMER_INTERVAL, window=context.window)
            context.window_manager.modal_handler_add(self)
            return {'RUNNING_MODAL'}
        except Exception as error:
            return self._handle_failure(context, error)

    def modal(self, context, event):
        # bpy.types.Event has no timer/source handle. Any TIMER may come from
        # another window timer; use a monotonic deadline to bound work instead.
        # Keep dispatch inside the rollback guard, not just the import itself.
        try:
            if self._batch.done:
                self._cleanup(context)
                return {'CANCELLED'}
            if event.type == 'ESC':
                self._batch.abort()
                self._cleanup(context)
                self.report({'INFO'}, _('preview.cancelled'))
                return {'CANCELLED'}
            if event.type != 'TIMER' or time.monotonic() < self._next_tick:
                return {'RUNNING_MODAL'}
            more = self._batch.step()
            count = len(self._batch.records)
            context.window_manager.progress_update(count)
            workspace = getattr(self, '_workspace', context.workspace)
            if workspace:
                workspace.status_text_set(_('preview.progress', count=count, total=len(self._batch.paths)))
            if more:
                # Count the interval after the expensive bake to allow redraws.
                self._next_tick = time.monotonic() + _TIMER_INTERVAL
                return {'RUNNING_MODAL'}
            count = self._batch.commit()
            self._cleanup(context)
            self.report({'INFO'}, _('preview.import.done', count=count))
            return {'FINISHED'}
        except Exception as error:
            return self._handle_failure(context, error)

    def _handle_failure(self, context, error):
        recovery_errors = []
        try:
            if self._batch:
                self._batch.abort()
        except Exception as recovery_error:
            recovery_errors.append(str(recovery_error))
        finally:
            try:
                self._cleanup(context)
            except Exception as cleanup_error:
                recovery_errors.append(str(cleanup_error))
        if recovery_errors:
            self.report({'ERROR'}, _('preview.import.recovery_failed',
                        error=str(error), recovery='; '.join(recovery_errors)))
        else:
            self.report({'ERROR'}, _('preview.import.failed', error=str(error)))
        return {'CANCELLED'}

    def _cleanup(self, context):
        wm = getattr(self, '_window_manager', context.window_manager)
        workspace = getattr(self, '_workspace', context.workspace)
        timer = getattr(self, '_timer', None)
        self._timer = None
        try:
            if timer is not None:
                wm.event_timer_remove(timer)
        finally:
            try:
                wm.progress_end()
            finally:
                if workspace:
                    workspace.status_text_set(None)

    def cancel(self, context):
        try:
            if self._batch:
                self._batch.abort()
        finally:
            self._cleanup(context)


class GEM2_OT_EndPreview(bpy.types.Operator):
    bl_idname = 'armature.gem2_end_preview'
    bl_label = _('preview.end.label')
    bl_description = _('preview.end.desc')
    bl_options = {'REGISTER', 'UNDO'}
    purge_actions: bpy.props.BoolProperty(name=_('preview.purge'),
                                         description=_('preview.purge.desc'), default=False)

    @classmethod
    def poll(cls, context):
        return (not _batches_busy() and context.object is not None
                and context.object.type == 'ARMATURE'
                and context.object.gem2_preview_state.active)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        try:
            purged = end_preview(context.object, self.purge_actions)
            self.report({'INFO'}, _('preview.end.done', count=purged))
            return {'FINISHED'}
        except Exception as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}


class GEM2_OT_GroupNLAClips(bpy.types.Operator):
    bl_idname = 'armature.gem2_group_nla_clips'
    bl_label = _('preview.grouping.label')
    bl_description = _('preview.grouping.desc')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        arm = context.object
        return (not _batches_busy() and arm is not None
                and arm.type == 'ARMATURE' and arm.gem2_preview_state.active)

    def execute(self, context):
        try:
            result = group_preview_clips_by_type(context.object)
            self.report({'INFO'}, _('preview.grouping.done',
                        count=result['moved'], tracks=result['created_tracks']))
            return {'FINISHED'}
        except Exception as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}


class GEM2_OT_CleanupPreview(bpy.types.Operator):
    bl_idname = 'armature.gem2_cleanup_preview'
    bl_label = _('preview.cleanup.label')
    bl_description = _('preview.cleanup.desc')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        arm = context.object
        if _batches_busy() or arm is None or arm.type != 'ARMATURE':
            return False
        state = arm.gem2_preview_state
        return bool(state.active or state.clips or state.owner or state.track_name
                    or _track_registry(arm))

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        try:
            count = cleanup_stale_preview(context.object)
            self.report({'INFO'}, _('preview.cleanup.done', count=count))
            return {'FINISHED'}
        except Exception as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}


class GEM2_OT_RefreshClips(bpy.types.Operator):
    bl_idname = 'armature.gem2_refresh_nla_clips'
    bl_label = _('preview.refresh')
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == 'ARMATURE'

    def execute(self, context):
        refresh_clips(context.object)
        return {'FINISHED'}


class GEM2_OT_GotoClip(bpy.types.Operator):
    bl_idname = 'armature.gem2_goto_nla_clip'
    bl_label = _('preview.goto')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        arm = context.object
        if arm is None or arm.type != 'ARMATURE' or _batches_busy():
            return False
        state = arm.gem2_preview_state
        return 0 <= state.clip_index < len(state.clips)

    def execute(self, context):
        arm = context.object
        state = arm.gem2_preview_state
        item = state.clips[state.clip_index]
        track = preview_track(arm)
        strip = track.strips.get(item.strip_name) if track else None
        if strip is None or strip.action != item.action:
            refresh_clips(arm)
            self.report({'WARNING'}, _('preview.err.stale'))
            return {'CANCELLED'}
        context.scene.frame_set(math.floor(strip.frame_start))
        return {'FINISHED'}


class GEM2_UL_PreviewClips(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.label(text=item.strip_name, icon='ACTION')
        row.label(text=str(item.frame_start))

    def filter_items(self, context, data, propname):
        items = getattr(data, propname)
        flags = bpy.types.UI_UL_list.filter_items_by_name(
            self.filter_name, self.bitflag_filter_item, items, 'strip_name') if self.filter_name else []
        return flags, []


class GEM2_PT_AnimationPreview(bpy.types.Panel):
    bl_label = _('preview.panel')
    bl_idname = 'GEM2_PT_AnimationPreview'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'GOH'
    bl_order = 12

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == 'ARMATURE'

    def draw(self, context):
        layout = self.layout
        layout.enabled = not _batches_busy()
        arm = context.object
        state = arm.gem2_preview_state
        layout.operator(ImportGEM2ANMSet.bl_idname, icon='IMPORT')
        layout.operator(GEM2_OT_RefreshClips.bl_idname, icon='FILE_REFRESH')
        if state.clips:
            layout.template_list('GEM2_UL_PreviewClips', '', state, 'clips', state, 'clip_index', rows=5)
            layout.operator(GEM2_OT_GotoClip.bl_idname, icon='PLAY')
        else:
            layout.label(text=_('preview.empty'))
        if state.active:
            layout.operator(GEM2_OT_GroupNLAClips.bl_idname, icon='GROUP')
            layout.operator(GEM2_OT_EndPreview.bl_idname, icon='LOOP_BACK')
        if GEM2_OT_CleanupPreview.poll(context):
            layout.operator(GEM2_OT_CleanupPreview.bl_idname, icon='TRASH')


CLASSES = (GEM2_PreviewClip, GEM2_PreviewState, ImportGEM2ANMSet,
           GEM2_OT_EndPreview, GEM2_OT_GroupNLAClips, GEM2_OT_CleanupPreview,
           GEM2_OT_RefreshClips, GEM2_OT_GotoClip,
           GEM2_UL_PreviewClips, GEM2_PT_AnimationPreview)


def register():
    from . import _set_owned_property, _remember_runtime
    registered = []
    try:
        for cls in CLASSES:
            bpy.utils.register_class(cls)
            registered.append(cls)
        _set_owned_property(bpy.types.Object, 'gem2_preview_state',
                            bpy.props.PointerProperty(type=GEM2_PreviewState), __name__)
        _remember_runtime(__import__(__name__, fromlist=['_ACTIVE_BATCHES']))
    except Exception:
        for cls in reversed(registered):
            bpy.utils.unregister_class(cls)
        raise


def unregister():
    from . import _remove_owned_property
    for batch in list(_ACTIVE_BATCHES.values()):
        batch.abort()
        operator = getattr(batch, 'operator', None)
        if operator is not None:
            operator._cleanup(bpy.context)
    _remove_owned_property(bpy.types.Object, 'gem2_preview_state', __name__)
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass

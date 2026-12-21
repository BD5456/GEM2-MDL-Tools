"""Pure filesystem boundary for staged GEM exports.

Only ordinary files are replaced. Preflight checks and rollback use the same
case-insensitive entity-path identities, but restore the original spelling.
"""
import os
import shutil
import stat
import tempfile


_WINDOWS_DEVICE_NAMES = frozenset({
    'CON', 'PRN', 'AUX', 'NUL', 'CONIN$', 'CONOUT$',
    *('COM' + digit for digit in '123456789\u00b9\u00b2\u00b3'),
    *('LPT' + digit for digit in '123456789\u00b9\u00b2\u00b3'),
})


def generated_device_stem(value, suffix):
    """Tag a generated reserved first component before any dotted suffix.

    Windows treats CON.part.png as a device too: adding a tag after ``part``
    does not fix it. This is only a naming transform, not path authorization;
    callers keep their existing syntax/length checks and strict overrides.
    """
    first, separator, remainder = value.partition('.')
    if first.upper() in _WINDOWS_DEVICE_NAMES:
        return first + suffix + separator + remainder
    return value


class ExportPathError(ValueError):
    def __init__(self, path, *, overlap=False):
        self.path = os.fspath(path)
        self.overlap = overlap
        super().__init__(('Export staging overlaps its destination: ' if overlap
                          else 'Unsafe export file or directory: ') + self.path)


def filesystem_path(path, *, force=False):
    """Extended Win32 paths are confined to Python filesystem operations."""
    path = os.fspath(path)
    if os.name == 'nt':
        # Extended Win32 paths do not accept forward-slash separators.
        path = os.path.normpath(path)
    if (os.name != 'nt' or not os.path.isabs(path)
            or path.startswith(('\\\\?\\', '\\\\.\\')) or (len(path) < 240 and not force)):
        return path
    if path.startswith('\\\\'):
        return '\\\\?\\UNC\\' + path.lstrip('\\')
    return '\\\\?\\' + path


def relative_path(value):
    """Canonical entity path, excluding Win32 aliases and external paths."""
    value = os.fspath(value).replace('\\', '/')
    parts = value.split('/')
    if (not value or value.startswith('/') or any(char in value for char in ':*?"<>|')
            or any(ord(char) < 32 for char in value)
            or any(part in ('', '.', '..') or part.endswith((' ', '.'))
                   or part.split('.')[0].upper() in _WINDOWS_DEVICE_NAMES for part in parts)):
        raise ExportPathError(value)
    return value


def path_identity(value):
    # Assets are consumed by the Windows engine even when authored elsewhere.
    return relative_path(value).casefold()


def is_link_stat(info):
    return (stat.S_ISLNK(info.st_mode)
            or bool(getattr(info, 'st_file_attributes', 0)
                    & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)))


def _lstat(path):
    try:
        return os.lstat(filesystem_path(path))
    except FileNotFoundError:
        return None


def _ordinary_directory(path, *, required=False):
    info = _lstat(path)
    if info is None and not required:
        return
    if info is None or is_link_stat(info) or not stat.S_ISDIR(info.st_mode):
        raise ExportPathError(path)


def _real_path(path):
    path = os.path.realpath(filesystem_path(path))
    if path.startswith('\\\\?\\UNC\\'):
        return '\\\\' + path[8:]
    if path.startswith('\\\\?\\'):
        return path[4:]
    return path


def validate_destination(root, relative):
    """Reject a linked parent, a non-directory parent, or non-file leaf."""
    _ordinary_directory(root)
    current = root
    parts = relative_path(relative).split('/')
    for index, part in enumerate(parts):
        current = os.path.join(current, part)
        info = _lstat(current)
        if info is None:
            continue
        expected = stat.S_ISREG if index == len(parts) - 1 else stat.S_ISDIR
        if is_link_stat(info) or not expected(info.st_mode):
            raise ExportPathError(current)
    # GetFinalPathName on Windows expands existing DOS 8.3 aliases too.
    # Distinct logical output paths must not address the same physical file.
    actual = os.path.relpath(_real_path(current), _real_path(root))
    if path_identity(actual) != path_identity(relative):
        raise ExportPathError(current)


def file_map(root, *, strict=False, skipped_links=None, excluded_roots=()):
    """Inventory ordinary files without following symlinks or junctions.

    Unrelated output links are left alone; a staging link is always an error.
    Destination paths which will actually be touched are checked separately.
    """
    root = os.path.abspath(os.fspath(root))
    _ordinary_directory(root, required=strict)
    if _lstat(root) is None:
        return {}
    result = {}
    excluded = {os.path.normcase(os.path.realpath(path)) for path in excluded_roots}

    def walk_error(error):
        raise error

    walk_root = filesystem_path(root, force=True)
    for directory, subdirs, filenames in os.walk(walk_root, onerror=walk_error):
        kept = []
        for name in subdirs:
            path = os.path.join(directory, name)
            logical = os.path.join(root, os.path.relpath(path, walk_root))
            if os.path.normcase(os.path.realpath(logical)) in excluded:
                continue
            info = _lstat(path)
            if info is None or is_link_stat(info) or not stat.S_ISDIR(info.st_mode):
                if info is not None and is_link_stat(info) and skipped_links is not None:
                    skipped_links.append(path)
                if strict:
                    raise ExportPathError(path)
            else:
                kept.append(name)
        subdirs[:] = kept
        for name in filenames:
            path = os.path.join(directory, name)
            info = _lstat(path)
            if info is None or is_link_stat(info) or not stat.S_ISREG(info.st_mode):
                if info is not None and is_link_stat(info) and skipped_links is not None:
                    skipped_links.append(path)
                if strict:
                    raise ExportPathError(path)
                continue
            relative = os.path.relpath(path, walk_root).replace('\\', '/')
            try:
                key = path_identity(relative)
            except ExportPathError:
                if strict:
                    raise
                continue
            if key in result:
                raise ExportPathError(path)
            result[key] = relative
    return result


def relative_files(root):
    return sorted(file_map(root, strict=True).values(), key=str.casefold)


def _make_parents(path, created):
    missing = []
    parent = os.path.dirname(path)
    while _lstat(parent) is None:
        missing.append(parent)
        parent = os.path.dirname(parent)
    for directory in reversed(missing):
        os.mkdir(filesystem_path(directory))
        created.append(directory)


def commit_staged_files(stage_dir, output_dir, stale_predicate, *, validate_output=None):
    """Commit generated files and explicit obsolete files as one transaction.

    An optional read-only validator runs on the actual destination before its
    original backups are discarded. Its error rolls back the entire commit;
    its return value is returned to the caller.
    """
    stage_dir = os.path.abspath(os.fspath(stage_dir))
    output_dir = os.path.abspath(os.fspath(output_dir))
    stage_real = os.path.normcase(_real_path(stage_dir))
    output_real = os.path.normcase(_real_path(output_dir))
    try:
        overlap = os.path.commonpath((stage_real, output_real)) in (stage_real, output_real)
    except ValueError:
        overlap = False
    # In particular, never enter a cleanup-finally for stage == output.
    if overlap:
        raise ExportPathError(stage_dir, overlap=True)
    new = file_map(stage_dir, strict=True)
    if not new:
        raise RuntimeError('Multipart staging directory is empty')
    old = file_map(output_dir)
    affected = set(new)
    affected.update(key for key, relative in old.items() if stale_predicate(relative))
    for key in sorted(affected):
        validate_destination(output_dir, new.get(key, old.get(key)))
        if key in new and key in old:
            target = os.path.join(output_dir, new[key])
            original = os.path.join(output_dir, old[key])
            if (_lstat(target) is None or not os.path.samefile(
                    filesystem_path(target), filesystem_path(original))):
                # A Unicode case-fold collision or case-sensitive directory
                # is not permission to remove a physically different file.
                raise ExportPathError(target)
    # Nothing has been moved until every destination has passed preflight.
    created = []
    backup_dir = None
    backed_up, committed = [], []
    preserve_backup = False
    try:
        # Directory/backup allocation can fail too (permissions, disk full).
        # Include every mutation after preflight in the rollback boundary.
        _make_parents(os.path.join(output_dir, '_leaf'), created)
        backup_dir = tempfile.mkdtemp(prefix='.gem2_backup_',
                                      dir=filesystem_path(os.path.dirname(output_dir)))
        for key in sorted(affected):
            if key not in old:
                continue
            relative = old[key]
            validate_destination(output_dir, relative)
            target, backup = os.path.join(output_dir, relative), os.path.join(backup_dir, relative)
            os.makedirs(filesystem_path(os.path.dirname(backup)), exist_ok=True)
            os.replace(filesystem_path(target), filesystem_path(backup))
            backed_up.append((key, relative))
        for key, relative in sorted(new.items()):
            validate_destination(output_dir, relative)
            staged, target = os.path.join(stage_dir, relative), os.path.join(output_dir, relative)
            _make_parents(target, created)
            os.replace(filesystem_path(staged), filesystem_path(target))
            committed.append((key, relative))
        return validate_output(output_dir) if validate_output is not None else None
    except BaseException as commit_error:
        rollback_errors = []
        # Remove new spellings BEFORE restoring originals. String comparison
        # after restore used to erase the recovered file on case-insensitive FS.
        for _key, relative in reversed(committed):
            target = os.path.join(output_dir, relative)
            try:
                validate_destination(output_dir, relative)
                if _lstat(target) is not None:
                    os.remove(filesystem_path(target))
            except (OSError, ValueError) as error:
                rollback_errors.append('remove new %s: %s' % (relative, error))
        for _key, relative in reversed(backed_up):
            backup, target = os.path.join(backup_dir, relative), os.path.join(output_dir, relative)
            try:
                validate_destination(output_dir, relative)
                _make_parents(target, created)
                os.replace(filesystem_path(backup), filesystem_path(target))
            except (OSError, ValueError) as error:
                rollback_errors.append('restore %s: %s' % (relative, error))
        for directory in reversed(created):
            try:
                os.rmdir(filesystem_path(directory))
            except OSError:
                pass  # Never remove a directory containing restored/user files.
        if rollback_errors:
            preserve_backup = True
            raise RuntimeError(
                'Multipart commit failed (%s); rollback was incomplete. '
                'Original backups were preserved at %s. Errors: %s'
                % (commit_error, backup_dir, '; '.join(rollback_errors))) from commit_error
        raise
    finally:
        shutil.rmtree(filesystem_path(stage_dir, force=True), ignore_errors=True)
        if backup_dir is not None and not preserve_backup:
            shutil.rmtree(filesystem_path(backup_dir, force=True), ignore_errors=True)
        if not preserve_backup:
            # A backup allocated inside a newly created output parent can keep
            # that parent nonempty during the first rollback cleanup pass.
            # Retry only our own empty directories after removing that backup.
            for directory in reversed(created):
                try:
                    os.rmdir(filesystem_path(directory))
                except OSError:
                    pass

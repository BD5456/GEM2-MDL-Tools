"""Shared texture-reference syntax, independent of Blender and the filesystem.

Format membership and #variant ownership must agree across resource lookup,
sidecar completion and obsolete-file protection. Search priority remains with
each caller; this module neither guesses shader semantics nor searches paths.
"""
import posixpath


MATERIAL_TEXTURE_KEYS = frozenset({'diffuse', 'bump', 'specular', 'height', 'lightmap'})
TEXTURE_FORMATS = frozenset({'.dds', '.tga', '.png', '.bmp', '.jpg', '.jpeg',
                             '.tif', '.tiff', '.ctm', '.ebm', '.tex'})


def texture_reference_parts(value):
    """Strip only known format suffixes; body.v2 is an extensionless stem."""
    value = str(value).replace('\\', '/')
    stem, extension = posixpath.splitext(value)
    if extension.casefold() in TEXTURE_FORMATS:
        return stem, extension.casefold()
    return value, ''


def texture_candidate_names(value, extensions):
    """Keep explicit format references and the caller's lookup priority."""
    _stem, extension = texture_reference_parts(value)
    return [value] if extension else [value + suffix for suffix in extensions]


def texture_family_member(reference, candidate):
    """Match one exact directory/base family, never a similar filename prefix.

    A # in a directory is not a variant delimiter. A directly referenced
    variant has the same family as its base. Explicit format references retain
    only that format; extensionless references protect all known alternatives.
    Callers must enforce their own source/output directory boundaries first.
    """
    stem, extension = texture_reference_parts(reference)
    candidate_stem, candidate_extension = texture_reference_parts(candidate)
    if not candidate_extension or (extension and extension != candidate_extension):
        return False
    directory, name = posixpath.split(stem)
    candidate_directory, candidate_name = posixpath.split(candidate_stem)
    return (directory.casefold() == candidate_directory.casefold()
            and name.split('#', 1)[0].casefold() == candidate_name.split('#', 1)[0].casefold())

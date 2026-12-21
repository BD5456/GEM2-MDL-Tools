# -*- coding: utf-8 -*-
"""Shared PMX/GOH material name classification and CJK→ASCII aliases.

Standard MMD body slots are named 体 / 肌 / torso, not BODY/SKIN. GEM2 PLY
requires ASCII material names, so those CJK tokens used to be stripped to
``_`` and then missed by ToonShaderConvert / mark_face. Apply the aliases
before sanitizing, and classify with the original semantic name as well.

This is the single rule source used by the exporter, marker tools and Companion.
"""
from __future__ import annotations

import os
import re

# Longer CJK tokens first so 手套 is not reduced to 手+Glove leftovers.
CJK_ALIASES = (
    ('连裤袜', 'Panst'),
    ('連褲襪', 'Panst'),
    ('高跟鞋', 'Heel'),
    ('身体', 'Body'),
    ('素体', 'Body'),
    ('胴体', 'Body'),
    ('皮肤', 'Skin'),
    ('皮膚', 'Skin'),
    ('肌色', 'Skin'),
    ('头发', 'Hair'),
    ('頭髮', 'Hair'),
    ('刘海', 'Bang'),
    ('劉海', 'Bang'),
    ('侧发', 'SideHair'),
    ('側髮', 'SideHair'),
    ('側髪', 'SideHair'),
    ('辫子', 'Braid'),
    ('辮子', 'Braid'),
    ('马尾', 'Ponytail'),
    ('馬尾', 'Ponytail'),
    ('手套', 'Glove'),
    ('靴下', 'Sock'),
    ('丝袜', 'Stocking'),
    ('絲襪', 'Stocking'),
    ('蕾丝', 'Lace'),
    ('蕾絲', 'Lace'),
    ('衣服', 'Cloth'),
    ('服装', 'Cloth'),
    ('裙子', 'Skirt'),
    ('裤子', 'Pant'),
    ('靴子', 'Boot'),
    ('帽子', 'Hat'),
    ('眼镜', 'Glasses'),
    ('眼鏡', 'Glasses'),
    ('武器', 'Weapon'),
    ('ボディ', 'Body'),
    ('スキン', 'Skin'),
    ('はだ', 'Skin'),
    ('顔', 'Face'),
    ('臉', 'Face'),
    ('脸', 'Face'),
    ('頭', 'Head'),
    ('髪', 'Hair'),
    ('髮', 'Hair'),
    ('体', 'Body'),
    ('肌', 'Skin'),
    ('裸', 'Body'),
    ('胴', 'Body'),
)

HAIR_TAGS = (
    'HAIR', 'TOUFA', '髪', '头发', '頭髮', '髮', 'BANG', 'FORELOCK',
    'MAEGAMI', 'KAMI', 'LIUHAI', '刘海', '劉海',
    'SIDELOCK', 'PONYTAIL', 'TWINTAIL', 'BRAID', 'AHOGE',
    '侧发', '側髮', '側髪', '辫子', '辮子', '马尾', '馬尾',
)
FACE_TAGS = (
    'FACE', 'EYE', 'HEAD', 'KAO', '顔', '脸', '臉', '頭',
    'MAYUGE', 'MAYUDGE',
)
BODY_TAGS = (
    'BODY', 'SKIN', 'FLESH', 'HADA', 'TORSO', 'NUDE', 'NAKED',
    'BASEBODY', 'N_BODY', 'O_BODY', 'CF_M_BODY', 'CF_N_BODY',
    '身体', '素体', '胴体', '皮肤', '皮膚', '肌色', '体', '肌', '裸', '胴',
    'ボディ', 'スキン', 'はだ',
    '腿', '腕', '胸', '腹', '尻', '手', '脚',
)
BODY_EXACT_STEMS = frozenset({
    'BODYSKIN', 'BODY', 'SKIN', 'FLESH', 'HADA', 'HADASKIN',
    'BASEBODY', 'BASE_BODY', 'N_BODY', 'O_BODY', 'CF_M_BODY', 'CF_N_BODY',
    'TORSO', 'NUDE', 'NAKED',
})

# Clothing exports sometimes retain a clothing slot prefix while the
# remainder says BodySkin (for example Cth3-BodySkin).  The prefix is the
# material identity; do not let the BODY substring classify it as skin.
CLOTH_PREFIX_RE = re.compile(r'^(?:CTH|CLOTH)\d*[-_]')
# KK's exported diffuse names retain the ORIGINAL clothing slot before '@'.
# This is stronger evidence than a mod author's incidental '*_body' name.
# Generic shared atlases (cloth_atlas, cloth1_d) are deliberately not included.
KK_CLOTHING_SLOT_RE = re.compile(
    r'^(?:CT_(?:CLOTHESTOP|CLOTHESBOT|BRA|SHORTS|PANST|GLOVES?|SOCKS?|SHOES?)'
    r'|C[FM]_M_(?:BRA|SHORTS|PANST|GLOVES?|SOCKS?|SHOES?|BODYTIGHTS))'
    r'(?=$|[@_.\s-])', re.I)
HAIR_ACCESSORY_RE = re.compile(
    r'hair[\s_-]*(?:acc(?:essory)?|clip|headset|item|band|pin|ornament)'
    r'|headset|earphone|ribbon|(?:^|[_ -])bow(?:$|[_ .-])'
    r'|髪飾|髪留|发饰|髮飾|发夹|髮夾|发箍|髮箍|蝴蝶结|蝴蝶結', re.I)
KK_ACCESSORY_SLOT_RE = re.compile(r'^SLOT\d+@', re.I)
ANIMAL_EAR_RE = re.compile(
    r'(?:^|[^a-z])(?:cat|neko|fox|wolf|animal|kemono|rabbit|bunny|dog|inu|bear)'
    r'[ _-]*(?:ears?|mimi)(?=$|[^a-z])'
    r'|猫耳|貓耳|狐耳|狼耳|獣耳|獸耳|兽耳|兎耳|うさ耳|ウサ耳|ネコミミ|ケモ耳', re.I)
PROTECTED_EQUIPMENT_RE = re.compile(
    r'(?:^|[\s_.@/-])(?:rifle|pistol|sword|weapon|grenade|cannon|gun)(?=$|[\s_.@/-])', re.I)
CLOTH_TAGS = (
    'SUIT', 'CLOTH', 'UNIFORM', 'PANTY', 'DRESS', 'OUTFIT', 'GLASSES',
    'GRENADE', 'WEAPON', 'SWORD', 'MASK', 'BRA', 'PANST', 'PANT',
    'SOCK', 'GLOVE', 'BOOT', 'SHOE', 'HAT', 'CAP', 'BELT', 'ARMOR',
    'LEOTARD', 'CLOAK', 'COAT', 'SKIRT', 'NECK', 'SCARF', 'WING',
    'TAIL', 'EAR', 'HORN', 'HAIR',
    'TIGHT', 'STOCKING', 'BODYSUIT', 'LEGGING', 'SWIM',
    'LACE', 'HEEL', 'LEGGING',
    '蕾丝', '蕾絲', '高跟', '镯', '甲', '环', '環', '金属',
    '手套', '靴下', '靴',
)
NEGATIVE_TAGS = (
    'LIGHT', 'GLASS', 'LAMP', 'HEADLIGHT', 'WINDOW', 'SCREEN',
    'SIGN', 'WHEEL', 'TRACK', 'TURRET', 'BARREL', 'GUN', 'CANNON',
    'BUILDING', 'WALL', 'ROOF', 'DOOR', 'CRATE', 'BOX',
    'DECAL', 'FOLIAGE', 'TREE', 'TERRAIN', 'SKY', 'WATER', 'FX',
    'BULLET', 'SHELL', 'AMMO', 'PORTRAIT', 'ICON', 'CURSOR',
)
EYE_DECAL_TAGS = (
    'EYELINE', 'EYELASH', 'EYEBROW', 'MAYUGE', 'MAYUDGE', 'BROW',
)
EYE_SKIP_TAGS = (
    'EYE', 'HITOMI', 'PUPIL', 'SIROME', 'SCLERA', 'IRIS',
    '瞳孔', '白目', '瞳', '目',
    'EYESHADOW', 'EYE_SHADOW', 'EYE_LID',
    'EYELID', 'EYEHI', 'EYE_HI', 'HIGHLIGHT',
)

_TOON_TYPES = frozenset({'hair', 'face', 'body', 'cloth'})


def apply_cjk_aliases(name):
    """Replace known CJK material/texture tokens with ASCII aliases."""
    value = str(name or '')
    for source, dest in CJK_ALIASES:
        if source in value:
            value = value.replace(source, dest)
    return value


def material_stem(name):
    """Uppercased ASCII stem after CJK aliasing (Body.mtl / 体.mtl → BODY)."""
    base = os.path.splitext(os.path.basename(str(name or '').replace('\\', '/')))[0]
    return apply_cjk_aliases(base).upper()


def is_body_exact_stem(stem):
    """True for Body / 体 / cf_m_body and torso_* harmony meshes."""
    value = re.sub(r'(?:[_*]\d+|\.\d{3})$', '', str(stem or ''))
    if value in BODY_EXACT_STEMS:
        return True
    return value.startswith('TORSO_') or value.startswith('TORSO-')


def _probe_text(*parts):
    joined = ' '.join(str(part or '') for part in parts)
    return joined + ' ' + joined.upper()


def _kk_original_hair(mtl_name, diffuse, semantic=None):
    """Read the original material AFTER '@', not just its export-slot prefix.

    This may resolve neutral/weak '*_body' names, but never overrides exact
    skin, eyes, garments, equipment or name-only ornaments/shared atlases.
    Native renderer provenance remains the stronger way to prove accessory hair.
    """
    stem = material_stem(diffuse)
    _slot, separator, original = stem.partition('@')
    if (not separator or not original or KK_CLOTHING_SLOT_RE.match(stem)
            or HAIR_ACCESSORY_RE.search(original)):
        return None
    names = (mtl_name, semantic)
    if (any(is_body_exact_stem(material_stem(name)) for name in names if name)
            or HAIR_ACCESSORY_RE.search(_probe_text(*names))
            or PROTECTED_EQUIPMENT_RE.search(_probe_text(*names))):
        return None
    if classify_material(mtl_name, None, semantic) not in ('unknown', 'body'):
        return None
    return original if classify_material(original) == 'hair' else None


def classify_material(mtl_name, diffuse=None, semantic=None):
    """Category of one material: hair/face/body/cloth/eye_skip/neg_skip/unknown."""
    # A clothing slot prefix outranks an incidental BODY/SKIN substring.
    # This keeps Cth3-BodySkin on the cloth path while exact BodySkin remains
    # a body material even when it uses a shared clothing atlas.
    for candidate in (material_stem(mtl_name), material_stem(semantic)):
        if candidate and CLOTH_PREFIX_RE.match(candidate):
            return 'cloth'
        if candidate and KK_CLOTHING_SLOT_RE.match(candidate):
            return 'cloth'
    if (KK_CLOTHING_SLOT_RE.match(material_stem(diffuse))
            and not any(is_body_exact_stem(material_stem(value))
                        for value in (mtl_name, semantic) if value)):
        return 'cloth'
    if diffuse and _kk_original_hair(mtl_name, diffuse, semantic):
        return 'hair'
    if (KK_ACCESSORY_SLOT_RE.match(material_stem(diffuse))
            and not any(is_body_exact_stem(material_stem(value))
                        for value in (mtl_name, semantic) if value)
            and classify_material(mtl_name, None, semantic) == 'body'):
        return 'cloth'  # An accessory named *_body is not anatomical skin.
    # Material semantics take priority over a shared atlas filename.
    if diffuse:
        named = classify_material(mtl_name, None, semantic)
        if named != 'unknown':
            return named
    text = _probe_text(mtl_name, diffuse, semantic)
    for tag in NEGATIVE_TAGS:
        if tag in text:
            return 'neg_skip'
    if any(tag in text for tag in EYE_DECAL_TAGS):
        return 'face'
    for tag in EYE_SKIP_TAGS:
        if tag in text:
            return 'eye_skip'
    for tag in HAIR_TAGS:
        if tag in text:
            return 'hair'
    has_face = any(tag in text for tag in FACE_TAGS)
    has_cloth = any(tag in text for tag in CLOTH_TAGS)
    if has_face and has_cloth:
        return 'cloth'
    if has_face:
        return 'face'
    stem = material_stem(mtl_name)
    sem_stem = material_stem(semantic) if semantic else ''
    if is_body_exact_stem(stem) or is_body_exact_stem(sem_stem):
        return 'body'
    if has_cloth:
        return 'cloth'
    if any(tag in text for tag in BODY_TAGS):
        return 'body'
    return 'unknown'


def toon_material_type(diffuse, semantic_name=None, material_name=None, source=None):
    """GFA ToonShaderConvert group, or None if this MTL should stay simple."""
    category = (classify_with_source(material_name or '', diffuse, source)['category']
                if source else classify_material(material_name or '', diffuse, semantic_name))
    if category in _TOON_TYPES:
        return category
    return None


def has_hair_identity(*values):
    """Match the hair token in native names, including SideHair/HairFront."""
    for value in values:
        text = re.sub(r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])', ' ', str(value or ''))
        if re.search(r'(?:^|[^a-z])hair(?=$|[^a-z])', text, re.I):
            return True
    return False


def classify_with_source(mtl_name, diffuse=None, source=None):
    """Native KK shader/name identities, then material/PMX/texture fallback.

    Callers must validate source identity before supplying a source record.
    Conflicting original names are not combined into a guessed category.
    """
    # Include only strong slot evidence here, before accepting a weak BODY
    # substring. Otherwise toki_body ignores ct_clothesTop@toki_body forever.
    named = classify_material(mtl_name)
    if not is_body_exact_stem(material_stem(mtl_name)):
        if KK_CLOTHING_SLOT_RE.match(material_stem(diffuse)):
            named = 'cloth'
        elif KK_ACCESSORY_SLOT_RE.match(material_stem(diffuse)) and named == 'body':
            named = 'cloth'
    render = (source or {}).get('kks_render') or {}
    native_name = render.get('native_name') or str(render.get('native_material') or '').rsplit('#', 1)[0]
    verified = (render.get('verified') is True and
                render.get('pmx_sha256') == str((source or {}).get('source_id') or '').rsplit(':', 1)[0])
    if verified and (render.get('role') == 'hair' or has_hair_identity(
            render.get('shader'), native_name,
            *(row.get('render') for row in render.get('renderers') or ()))):
        return {'category': 'hair', 'evidence': 'verified-kks-renderer',
                'source_id': source.get('source_id'),
                'source_names': [source.get('name'), source.get('name_en')],
                'original_material': native_name,
                'source_renderers': render.get('renderers'), 'source_shader': render.get('shader')}
    if verified and re.match(r'c[fm]_m_', native_name, re.I):
        original = classify_material(native_name)
        if original != 'unknown':
            return {'category': original, 'evidence': 'verified-kks-original-name',
                    'source_id': source.get('source_id'), 'original_material': native_name}
    source_categories = {classify_material(name) for name in
                         ((source or {}).get('name'), (source or {}).get('name_en')) if name}
    if verified and render.get('role') == 'ears':
        return {'category': 'cloth', 'evidence': 'verified-kks-renderer',
                'source_id': source.get('source_id'),
                'source_names': [source.get('name'), source.get('name_en')],
                'source_renderers': render.get('renderers'), 'source_shader': render.get('shader')}
    original_hair = _kk_original_hair(mtl_name, diffuse)
    if original_hair and not source_categories.difference(('hair', 'unknown')):
        return {'category': 'hair', 'evidence': 'kk-original-material-suffix',
                'original_material': original_hair}
    if named != 'unknown':
        return {'category': named, 'evidence': 'material-name'}
    if source:
        names = [source.get('name'), source.get('name_en')]
        categories = {classify_material(name) for name in names if name}
        categories.discard('unknown')
        if len(categories) == 1:
            return {'category': categories.pop(), 'evidence': 'verified-pmx-name',
                    'source_id': source.get('source_id'), 'source_names': names}
        if len(categories) > 1:
            return {'category': 'unknown', 'evidence': 'conflicting-pmx-names',
                    'source_id': source.get('source_id'), 'source_names': names}
    return {'category': classify_material(mtl_name, diffuse), 'evidence': 'texture-name-fallback'}


def character_surface_kind(mtl_name, diffuse=None, semantic=None, source=None):
    """Non-skin character routes, separate from the face/body classifier.

    Native KK JSON hair identities take priority. Name-only fallback retains
    its accessory/skin/eye/equipment exclusions for models without that data.
    """
    classified = classify_with_source(mtl_name, diffuse, source) if source else None
    category = classified['category'] if classified else classify_material(mtl_name, diffuse, semantic)
    if category == 'hair' and classified and classified['evidence'] == 'verified-kks-renderer':
        return 'hair'
    text = _probe_text(mtl_name, diffuse, semantic,
                       (source or {}).get('name'), (source or {}).get('name_en'),
                       ((source or {}).get('kks_render') or {}).get('native_name'))
    if PROTECTED_EQUIPMENT_RE.search(_probe_text(
            mtl_name, semantic, (source or {}).get('name'), (source or {}).get('name_en'))):
        return None
    render = (source or {}).get('kks_render') or {}
    if (render.get('verified') is True
            and render.get('pmx_sha256') == str((source or {}).get('source_id') or '').rsplit(':', 1)[0]
            and render.get('role') in ('ornament', 'protected', 'ambiguous')):
        return None
    # Ear accessories have their own opt-in route. A shared ear atlas is not
    # evidence, and anatomical skin/face/eyes never become hair or accessories.
    if category not in ('face', 'body', 'eye_skip', 'neg_skip'):
        verified_ears = (render.get('verified') is True and render.get('role') == 'ears'
                         and render.get('pmx_sha256') == str((source or {}).get('source_id') or '').rsplit(':', 1)[0])
        ear_names = _probe_text(mtl_name, semantic, (source or {}).get('name'), (source or {}).get('name_en'))
        if verified_ears or (ANIMAL_EAR_RE.search(ear_names) and not HAIR_ACCESSORY_RE.search(ear_names)):
            return 'ears'
    if category == 'hair':
        if render.get('verified') is True and render.get('role') == 'cloth':
            return None
        return None if HAIR_ACCESSORY_RE.search(text) else 'hair'
    if category != 'cloth':
        return None
    if KK_ACCESSORY_SLOT_RE.match(material_stem(diffuse)):
        return None  # Halo/equipment: no garment light just from a 'body' name.
    if re.search(r'body[_ -]?tights?|bodysuit|leotard|紧身衣|緊身衣', text, re.I):
        return 'bodytights'
    if re.search(r'glove|mitten|tebukuro|手套|手袋|グローブ', text, re.I):
        return 'gloves'
    if re.search(r'panst|pantyhose|stocking|stoking|legging|legwear|nylon|丝袜|絲襪|连裤袜|連褲襪', text, re.I):
        return 'stockings'
    if re.search(r'(?<![a-z])socks?(?!et)|[_-]socks?|靴下|棉袜|短袜', text, re.I):
        return 'socks'
    return 'cloth'

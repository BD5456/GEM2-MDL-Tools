"""Native resource targets are independent of PMX alignment and entity rebuilds."""


TARGETS = ('PRESERVE', 'GOH', 'MOWAS2')
FIXED_OPERATOR_TARGETS = {'gem2.export_vehicle_to_mowas2': 'MOWAS2',
                          'gem2.export_vehicle_to_goh': 'GOH'}
OBJECT_TYPES = ('AUTO', 'HUMAN', 'HEADGEAR', 'WEAPON', 'EQUIPMENT', 'AMMO',
                'VEHICLE', 'ARTILLERY', 'EMPLACEMENT', 'BUILDING', 'PROP',
                'VEGETATION', 'ANIMAL', 'OTHER')
# Stable RNA identifiers/numbers: append future choices, never renumber saved ones.
OBJECT_TYPE_IDS = {'AUTO': 0, 'HUMAN': 1, 'HEADGEAR': 2, 'WEAPON': 3,
                   'EQUIPMENT': 4, 'AMMO': 5, 'VEHICLE': 6, 'ARTILLERY': 7,
                   'EMPLACEMENT': 8, 'BUILDING': 9, 'PROP': 10,
                   'VEGETATION': 11, 'ANIMAL': 12, 'OTHER': 13}


def normalize_object_type(value=None):
    if value is None:
        return 'AUTO'
    if not isinstance(value, str):
        raise ValueError('Unsupported export object type: %r' % (value,))
    choice = value.strip().upper() or 'AUTO'
    if choice not in OBJECT_TYPES:
        raise ValueError('Unsupported export object type: %s' % value)
    return choice


def classify_export_object(contract=None, object_type='AUTO'):
    """Resolve policy intent without inventing DEFs, skeletons or chassis proof."""
    choice = normalize_object_type(object_type)
    source = contract or {}
    detected = source.get('category') or 'unknown'
    category = (detected if choice == 'AUTO' else 'equipment' if choice == 'HEADGEAR'
                else 'unknown' if choice == 'OTHER' else choice.lower())
    return {'selection': choice, 'manual': choice != 'AUTO',
            'category': category, 'detected_category': detected,
            'vehicle_kind': source.get('vehicle_kind')
                if category in {'vehicle', 'artillery'} and category == detected else None,
            'definition': source.get('definition'),
            'classification_error': source.get('classification_error'),
            'differs_from_detected': choice != 'AUTO' and category != detected}


def headgear_type_allowed(object_type='AUTO'):
    return normalize_object_type(object_type) in {'AUTO', 'HEADGEAR', 'EQUIPMENT'}


def normalize_target(target=None):
    value = str(target or 'PRESERVE').strip().upper()
    if value not in TARGETS:
        raise ValueError('Unsupported native export target: %s' % target)
    return value


def operator_target(operator):
    return FIXED_OPERATOR_TARGETS.get(getattr(operator, 'bl_idname', ''),
                                     normalize_target(getattr(operator, 'target_game', None)))

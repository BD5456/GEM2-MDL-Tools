"""Shared D3D9 FVF offsets, usable without Blender or a scene."""

D3DFVF_XYZ = 0x0002
D3DFVF_XYZB1 = 0x0006
D3DFVF_XYZB2 = 0x0008
D3DFVF_XYZB3 = 0x000A
D3DFVF_XYZB4 = 0x000C
D3DFVF_XYZB5 = 0x000E
D3DFVF_NORMAL = 0x0010
D3DFVF_PSIZE = 0x0020
D3DFVF_DIFFUSE = 0x0040
D3DFVF_SPECULAR = 0x0080
D3DFVF_TEX1 = 0x0100
D3DFVF_TEX2 = 0x0200
D3DFVF_TEX3 = 0x0300
D3DFVF_TEX8 = 0x0800
D3DFVF_LASTBETA_UBYTE4 = 0x1000


def parse_fvf_layout(fvf_flags):
    """Return field offsets and byte sizes, preserving the native layout."""
    layout = {}
    offset = 0

    pos_size = 12
    layout['POSITION'] = (offset, pos_size)
    offset += pos_size

    skin_bw_count = 0
    fvf_xyz = fvf_flags & 0x0E
    if fvf_xyz == D3DFVF_XYZB5:
        skin_bw_count = 5
    elif fvf_xyz == D3DFVF_XYZB4:
        skin_bw_count = 4
    elif fvf_xyz == D3DFVF_XYZB3:
        skin_bw_count = 3
    elif fvf_xyz == D3DFVF_XYZB2:
        skin_bw_count = 2
    elif fvf_xyz == D3DFVF_XYZB1:
        skin_bw_count = 1
    has_skin = skin_bw_count > 0
    skin_size = skin_bw_count * 4
    if has_skin:
        layout['SKIN'] = (offset, skin_size)
        offset += skin_size

    if fvf_flags & D3DFVF_NORMAL:
        layout['NORMAL'] = (offset, 12)
        offset += 12

    if fvf_flags & D3DFVF_PSIZE:
        layout['PSIZE'] = (offset, 4)
        offset += 4

    if fvf_flags & D3DFVF_DIFFUSE:
        layout['DIFFUSE'] = (offset, 4)
        offset += 4

    if fvf_flags & D3DFVF_SPECULAR:
        layout['SPECULAR'] = (offset, 4)
        offset += 4

    tex_count = (fvf_flags >> 8) & 0x0F
    if tex_count > 0:
        layout['TEX'] = (offset, tex_count * 8)
        offset += tex_count * 8

    return layout, has_skin, offset

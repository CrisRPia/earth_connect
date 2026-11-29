"""IDs of the 384 published Earth ECV3 packs, matching src/shader-test/earth-tiles.ts."""

_MASK = (
    0x03FF7FC0,
    0xFFFFFFFF,
    0xFFFFFFFF,
    0xFFFF8FF7,
    0x3FFFA7F0,
    0x3FFFC7E3,
    0xDFFFE7E7,
    0xFFDFCFC7,
    0xFF7F7F8F,
    0xFD3EBE0F,
    0xFC1E1F5D,
    0xFC46CF01,
    0xC0593600,
    0x5FB03E00,
    0xFFFFFFFF,
    0xFFFFFFFF,
)

EARTH_LAND_PACK_IDS = tuple(
    pack_id for pack_id in range(32 * len(_MASK)) if _MASK[pack_id >> 5] & (1 << (pack_id & 31))
)

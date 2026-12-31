"""``navigation.game_cache`` 的离线回归：合成二进制 + 本机真实缓存只读解析。"""
from __future__ import annotations

import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "agent")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from obsyc.agent.navigation.game_cache import (  # noqa: E402
    BtidLayerMask,
    GameCacheFormatError,
    MapKey,
    NavPolygon,
    WorldGrid,
    build_btid_masks,
    discover_game_cache,
    load_game_cache_set,
    parse_btid,
    parse_nvdb,
    rasterize_navmesh,
)

REAL_ROOT = (
    Path(os.environ.get("USERPROFILE") or Path.home())
    / "AppData"
    / "LocalLow"
    / "miHoYo"
    / "星布谷地"
)


def build_btid(
    regions: list[list[tuple[int, int]]],
    *,
    scene: int = 2,
    map_id: int = 10000040,
    version: int = 2,
    magic: bytes = b"BTID",
    trailing: bytes = b"",
) -> bytes:
    # 24B 头 = magic + 5*u32（version/scene/map_id/unknown/region_count）。
    out = bytearray(
        magic + struct.pack("<IIIII", version, scene, map_id, 0, len(regions))
    )
    for cells in regions:
        # 24B 区域头 = 5 个未知 u32 + 单元格数；客户端只读最后一项。
        out += struct.pack("<IIIIII", 0, 0, 0, 0, 0, len(cells))
        for gx, gz in cells:
            out += struct.pack("<hh", gx, gz)
    return bytes(out) + trailing


def poly_bytes(
    indices: tuple[int, ...],
    *,
    flags: int = 0,
    kind: int = 0,
    edge_count: int | None = None,
    first_index: int | None = None,
) -> bytes:
    buf = bytearray(32)
    if first_index is not None:
        struct.pack_into("<H", buf, 0, first_index)
    else:
        for k, index in enumerate(indices[:6]):
            struct.pack_into("<H", buf, k * 2, index)
    struct.pack_into("<H", buf, 24, flags)
    buf[27] = kind & 0xFF
    buf[28] = (len(indices) if edge_count is None else edge_count) & 0xFF
    return bytes(buf)


def build_tile(
    verts: list[tuple[float, float, float]],
    polygons: list[bytes],
    *,
    version: int = 16,
    magic: bytes = b"VAND",
    trailer: bytes = b"\x00" * 16,
    extra: bytes = b"",
    length_adjust: int = 0,
) -> bytes:
    header = bytearray(72)
    header[0:4] = magic
    struct.pack_into("<i", header, 4, version)
    struct.pack_into("<i", header, 20, len(polygons))
    struct.pack_into("<i", header, 24, len(verts))
    body = b"".join(struct.pack("<fff", *v) for v in verts) + b"".join(polygons)
    length = 72 + len(body) + len(extra) + length_adjust
    return struct.pack("<I", length) + bytes(header) + body + extra + trailer


def build_nvdb(
    tiles: list[bytes],
    *,
    map_id: int = 10000040,
    surface_name: bytes = b"NavmeshSurface_0",
    magic: bytes = b"NVDB",
    surface_count: int | None = None,
    extra_surfaces: tuple[tuple[bytes, list[bytes]], ...] = (),
) -> bytes:
    surfaces = [(surface_name, tiles), *extra_surfaces]
    out = bytearray(
        magic
        + struct.pack("<I", map_id)
        + b"\x00" * 8
        + struct.pack("<I", len(surfaces) if surface_count is None else surface_count)
    )
    for name, surface_tiles in surfaces:
        payload = name + struct.pack("<I", len(surface_tiles)) + b"".join(surface_tiles)
        # size 覆盖 nameLen 字段、name、tileCount 与全部 tile（不含 size 自身）。
        size = 8 + len(name) + sum(len(tile) for tile in surface_tiles)
        out += struct.pack("<II", size, len(name)) + payload
    return bytes(out)


def sample_quad(
    x0: float = 2.25, x1: float = 5.75, z0: float = 4.25, z1: float = 7.75
) -> tuple[list[tuple[float, float, float]], bytes]:
    verts = [
        (x0, 2.0 + 0.1 * x0 + 0.2 * z0, z0),
        (x1, 2.0 + 0.1 * x1 + 0.2 * z0, z0),
        (x1, 2.0 + 0.1 * x1 + 0.2 * z1, z1),
        (x0, 2.0 + 0.1 * x0 + 0.2 * z1, z1),
    ]
    return verts, poly_bytes((0, 1, 2, 3), flags=8)


SMALL_GRID = WorldGrid(
    gx_min=0,
    gz_min=0,
    width=16,
    height=12,
    meters_per_cell=1.0,
    origin_gx=0.0,
    origin_gz=0.0,
)


class WorldGridTests(unittest.TestCase):
    def test_defaults_match_client_contract(self) -> None:
        grid = WorldGrid()
        self.assertEqual(
            (
                grid.gx_min,
                grid.gz_min,
                grid.width,
                grid.height,
                grid.meters_per_cell,
                grid.origin_gx,
                grid.origin_gz,
            ),
            (320, 128, 208, 144, 0.6, 416.0, 208.0),
        )
        self.assertEqual(grid.cell_count, 208 * 144)

    def test_grid_position_flips_y_axis(self) -> None:
        grid = WorldGrid()
        self.assertEqual(grid.grid_position(320, 128), (0, 143))
        self.assertEqual(grid.grid_position(527, 271), (207, 0))
        self.assertEqual(grid.grid_position(416, 208), (96, 63))

    def test_world_position_and_inverse(self) -> None:
        grid = WorldGrid()
        self.assertEqual(grid.world_position(0.0, 0.0), (96.0, 63.0))
        self.assertEqual(grid.cell_to_world(96, 63), (0.0, 0.0))
        for col, row in ((0, 0), (207, 143), (96, 63), (12.5, 33.25), (207.0, 0.0)):
            x, z = grid.cell_to_world(col, row)
            back_col, back_row = grid.world_position(x, z)
            self.assertAlmostEqual(back_col, col, places=9)
            self.assertAlmostEqual(back_row, row, places=9)

    def test_cell_index_and_bounds(self) -> None:
        grid = WorldGrid()
        self.assertEqual(grid.cell_index(95.5, 63.5), (96, 64))
        self.assertTrue(grid.in_bounds(0, 143))
        self.assertFalse(grid.in_bounds(208, 0))
        self.assertFalse(grid.in_bounds(0, -1))


class BtidParserTests(unittest.TestCase):
    def test_parses_multiple_regions(self) -> None:
        data = build_btid([[(403, 140), (404, 141)], [(320, 128)]])
        self.assertEqual(
            parse_btid(data), [(403, 140), (404, 141), (320, 128)]
        )

    def test_empty_regions(self) -> None:
        self.assertEqual(parse_btid(build_btid([])), [])
        self.assertEqual(parse_btid(build_btid([[]])), [])

    def test_rejects_magic_and_version(self) -> None:
        with self.assertRaises(GameCacheFormatError):
            parse_btid(build_btid([[(1, 2)]], magic=b"BTIE"))
        with self.assertRaises(GameCacheFormatError):
            parse_btid(build_btid([[(1, 2)]], version=3))

    def test_rejects_truncation(self) -> None:
        valid = build_btid([[(1, 2), (3, 4)]])
        cases = [
            valid[:23],  # 头部不足 24B
            valid[:30],  # 区域头不足 24B
            valid[:24 + 24 + 2],  # 单元格不足 count*4
        ]
        for data in cases:
            with self.assertRaises(GameCacheFormatError):
                parse_btid(data)
        huge_regions = bytearray(valid)
        struct.pack_into("<I", huge_regions, 20, 0xFFFFFFFF)
        with self.assertRaises(GameCacheFormatError):
            parse_btid(bytes(huge_regions))
        huge_count = bytearray(valid)
        struct.pack_into("<I", huge_count, 24 + 20, 0xFFFFFFFF)
        with self.assertRaises(GameCacheFormatError):
            parse_btid(bytes(huge_count))

    def test_rejects_trailing_bytes(self) -> None:
        with self.assertRaises(GameCacheFormatError):
            parse_btid(build_btid([[(1, 2)]], trailing=b"\x00"))

    def test_key_checks_scene_and_map(self) -> None:
        data = build_btid([[(1, 2)]], scene=2, map_id=10000040)
        self.assertEqual(parse_btid(data, key=(2, 10000040)), [(1, 2)])
        self.assertEqual(
            parse_btid(data, key=MapKey(2, 10000040)), [(1, 2)]
        )
        with self.assertRaises(GameCacheFormatError):
            parse_btid(data, key=(2, 10000041))
        with self.assertRaises(GameCacheFormatError):
            parse_btid(data, key=(9, 10000040))


class NvdbParserTests(unittest.TestCase):
    def _verts(self) -> list[tuple[float, float, float]]:
        return [
            (0.0, 0.0, 0.0),
            (10.0, 0.0, 0.0),
            (10.0, 0.0, 10.0),
            (0.0, 0.0, 10.0),
            (5.0, 2.0, 5.0),
        ]

    def test_parses_kind_zero_polygons_and_flags(self) -> None:
        tile = build_tile(
            self._verts(),
            [
                poly_bytes((0, 1, 2, 3), flags=8),
                poly_bytes((0, 1, 4), flags=1),
                # 非导航多边形即使边数异常也应跳过，与客户端行为一致。
                poly_bytes((0, 1, 2), flags=7, kind=1, edge_count=9),
            ],
        )
        polygons = parse_nvdb(build_nvdb([tile]))
        self.assertEqual(len(polygons), 2)
        self.assertEqual(polygons[0].edge_count, 4)
        self.assertEqual(polygons[0].flags, 8)
        self.assertEqual(polygons[0].vertices[2], (10.0, 0.0, 10.0))
        self.assertEqual(polygons[1].edge_count, 3)
        self.assertEqual(polygons[1].flags, 1)
        self.assertEqual(polygons[1].vertices[2], (5.0, 2.0, 5.0))

    def test_selects_surface_entries(self) -> None:
        tile0 = build_tile(self._verts(), [poly_bytes((0, 1, 2), flags=1)])
        tile1 = build_tile(self._verts(), [poly_bytes((0, 1, 2, 3), flags=16)])
        data = build_nvdb([tile0], extra_surfaces=((b"NavmeshSurface_1", [tile1]),))
        first = parse_nvdb(data, surface=0)
        second = parse_nvdb(data, surface=1)
        self.assertEqual((len(first), first[0].flags), (1, 1))
        self.assertEqual((len(second), second[0].flags), (1, 16))
        with self.assertRaises(GameCacheFormatError):
            parse_nvdb(data, surface=2)
        with self.assertRaises(GameCacheFormatError):
            parse_nvdb(data, surface=-1)

    def test_rejects_bad_header_and_tile_version(self) -> None:
        valid = build_nvdb([build_tile(self._verts(), [poly_bytes((0, 1, 2))])])
        with self.assertRaises(GameCacheFormatError):
            parse_nvdb(valid[:19])
        with self.assertRaises(GameCacheFormatError):
            parse_nvdb(
                build_nvdb(
                    [build_tile(self._verts(), [poly_bytes((0, 1, 2))])],
                    magic=b"NVDA",
                )
            )
        with self.assertRaises(GameCacheFormatError):
            parse_nvdb(
                build_nvdb(
                    [
                        build_tile(
                            self._verts(),
                            [poly_bytes((0, 1, 2))],
                            version=15,
                        )
                    ]
                )
            )

    def test_rejects_truncated_surface_and_tile(self) -> None:
        tile = build_tile(self._verts(), [poly_bytes((0, 1, 2))])
        valid = build_nvdb([tile])
        # 截掉文件尾 -> surface 的 end 超出文件长度。
        with self.assertRaises(GameCacheFormatError):
            parse_nvdb(valid[:-8])
        # 去掉 tile 主体，仅留 surface 头/tileCount。
        surface_header_end = 20 + 8 + len(b"NavmeshSurface_0") + 4
        with self.assertRaises(GameCacheFormatError):
            parse_nvdb(valid[:surface_header_end])
        # length 字段小于 72（VAND 头都放不下）。
        tiny_length = bytearray(
            build_tile(self._verts(), [poly_bytes((0, 1, 2))])
        )
        struct.pack_into("<I", tiny_length, 0, 71)
        with self.assertRaises(GameCacheFormatError):
            parse_nvdb(build_nvdb([bytes(tiny_length)]))
        # 顶点/多边形数据超出 tile length。
        short_tile = build_tile(
            self._verts(), [poly_bytes((0, 1, 2))], length_adjust=-36
        )
        with self.assertRaises(GameCacheFormatError):
            parse_nvdb(build_nvdb([short_tile]))

    def test_rejects_bad_polygon_contract(self) -> None:
        cases = [
            poly_bytes((0, 1, 2), edge_count=2),
            poly_bytes((0, 1, 2), edge_count=7),
            poly_bytes((0, 1, 2), first_index=5),  # 顶点索引越界
        ]
        for bad in cases:
            data = build_nvdb([build_tile(self._verts(), [bad])])
            with self.assertRaises(GameCacheFormatError):
                parse_nvdb(data)

    def test_key_checks_map_id_only(self) -> None:
        data = build_nvdb(
            [build_tile(self._verts(), [poly_bytes((0, 1, 2))])],
            map_id=10000040,
        )
        self.assertEqual(len(parse_nvdb(data, key=(2, 10000040))), 1)
        # NVDB 头不记录 scene，因此 scene 不同仍可解析；map_id 不符必须拒绝。
        self.assertEqual(len(parse_nvdb(data, key=(9, 10000040))), 1)
        with self.assertRaises(GameCacheFormatError):
            parse_nvdb(data, key=(2, 10000041))


class RasterizationTests(unittest.TestCase):
    def test_world_grid_rasterization_and_flags(self) -> None:
        verts, quad = sample_quad()
        nav = rasterize_navmesh([NavPolygon(verts, 8)], SMALL_GRID)
        self.assertEqual(nav.height.shape, (SMALL_GRID.height, SMALL_GRID.width))
        self.assertEqual(nav.flags.shape, nav.height.shape)
        self.assertEqual(nav.height.dtype, np.float32)
        self.assertEqual(nav.flags.dtype, np.uint16)
        self.assertEqual(nav.coverage.dtype, np.float32)
        self.assertEqual(nav.covered_cells, 9)  # cols 3..5, rows 4..6
        self.assertAlmostEqual(nav.coverage_mean, 9 / (16 * 12), places=6)
        self.assertEqual(int(nav.flags[5, 4]), 8)
        self.assertAlmostEqual(float(nav.height[5, 4]), 3.6, places=4)
        self.assertEqual(float(nav.coverage[5, 4]), 1.0)
        self.assertTrue(np.isnan(nav.height[0, 0]))

    def test_higher_platform_overwrites_lower(self) -> None:
        verts, _ = sample_quad()
        low = NavPolygon(
            [(x, 1.0, z) for x, _, z in verts], flags=1
        )
        high = NavPolygon(
            [(x, 5.0, z) for x, _, z in verts], flags=16
        )
        nav = rasterize_navmesh([high, low], SMALL_GRID)
        self.assertEqual(int(nav.flags[5, 4]), 16)
        self.assertAlmostEqual(float(nav.height[5, 4]), 5.0, places=4)

    def test_supersampling_shape_and_range(self) -> None:
        verts, _ = sample_quad()
        nav = rasterize_navmesh([NavPolygon(verts, 8)], SMALL_GRID, samples=2)
        self.assertEqual(nav.height.shape, (SMALL_GRID.height, SMALL_GRID.width))
        self.assertEqual(nav.samples, 2)
        self.assertGreater(nav.covered_cells, 0)
        self.assertGreaterEqual(float(nav.coverage.min()), 0.0)
        self.assertLessEqual(float(nav.coverage.max()), 1.0)

    def test_empty_navmesh(self) -> None:
        nav = rasterize_navmesh([], SMALL_GRID)
        self.assertEqual(nav.covered_cells, 0)
        self.assertIsNone(nav.height_range())
        self.assertTrue(np.isnan(nav.height).all())

    def test_rejects_invalid_polygon(self) -> None:
        with self.assertRaises(ValueError):
            NavPolygon([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], 0)


class BtidLayerMaskTests(unittest.TestCase):
    def test_mask_counts_only_in_grid_cells(self) -> None:
        layer = BtidLayerMask.from_cells(
            "OpenArea",
            [(0, 0), (2, 3), (99, 99), (-1, 0), (0, 0)],
            SMALL_GRID,
        )
        self.assertEqual(layer.raw_count, 5)
        self.assertEqual(layer.count, 2)  # (0,0) 重复一次 + (2,3)
        self.assertAlmostEqual(layer.coverage, 2 / (16 * 12))
        self.assertTrue(layer.mask[11, 0])  # gz=0 -> row=11
        self.assertTrue(layer.mask[8, 2])  # gz=3 -> row=8
        self.assertEqual(layer.mask.dtype, np.bool_)
        self.assertFalse(layer.mask.flags.writeable)

    def test_build_masks_from_mapping_and_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            open_area = root / "2_10000040_OpenArea.bin"
            beach = root / "2_10000040_Beach.bin"
            open_area.write_bytes(build_btid([[(1, 2)]], map_id=10000040))
            beach.write_bytes(build_btid([[(3, 4)]], map_id=10000040))
            mapping = build_btid_masks(
                {"OpenArea": open_area, "Beach": beach},
                SMALL_GRID,
                key=(2, 10000040),
            )
            sequence = build_btid_masks(
                [open_area, beach], SMALL_GRID, key=MapKey(2, 10000040)
            )
            self.assertEqual(sorted(mapping), ["Beach", "OpenArea"])
            self.assertEqual(sorted(sequence), ["Beach", "OpenArea"])
            self.assertEqual(mapping["OpenArea"].raw_count, 1)
            self.assertEqual(sequence["Beach"].raw_count, 1)


def _cache_snapshot(root: Path, uid: str) -> dict[Path, tuple[int, int]]:
    snapshot = {}
    for kind in ("Navmesh", "BlockTerrainInfo"):
        for path in (root / kind / f"Uid_{uid}").rglob("*"):
            stat = path.stat()
            snapshot[path] = (stat.st_size, stat.st_mtime_ns)
    return snapshot


class DiscoveryTests(unittest.TestCase):
    def _make_tree(self, root: Path) -> tuple[Path, Path]:
        nav_dir = root / "Navmesh" / "Uid_42"
        btid_dir = root / "BlockTerrainInfo" / "Uid_42"
        other_nav = root / "Navmesh" / "Uid_7"
        for path in (nav_dir, btid_dir, other_nav):
            path.mkdir(parents=True, exist_ok=True)

        verts, quad = sample_quad()
        tile_40 = build_tile(verts, [quad])
        nav_40 = build_nvdb([tile_40], map_id=10000040)
        nav_41 = build_nvdb([tile_40], map_id=10000041)
        old_nav = nav_dir / "navmesh_2_10000040_-1.nav"
        new_nav = nav_dir / "navmesh_2_10000040_-2.nav"
        old_nav.write_bytes(nav_40)
        new_nav.write_bytes(nav_40)
        (nav_dir / "navmesh_2_10000041_7.nav").write_bytes(nav_41)
        (other_nav / "navmesh_3_5_1.nav").write_bytes(nav_40)
        os.utime(old_nav, ns=(1_000_000_000, 1_000_000_000))
        os.utime(new_nav, ns=(2_000_000_000, 2_000_000_000))

        (btid_dir / "2_10000040_OpenArea.bin").write_bytes(
            build_btid([[(1, 2)]], map_id=10000040)
        )
        (btid_dir / "2_10000040_Beach.bin").write_bytes(
            build_btid([[(3, 4)]], map_id=10000040)
        )
        (btid_dir / "2_10000041_OpenArea.bin").write_bytes(
            build_btid([[(5, 6)]], map_id=10000041)
        )
        (btid_dir / "9_9_OpenArea.bin").write_bytes(
            build_btid([[(7, 8)]], scene=9, map_id=9)
        )
        (btid_dir / "ignored.txt").write_text("not a btid", encoding="utf-8")
        return old_nav, new_nav

    def test_pairs_sets_and_keeps_layer_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, new_nav = self._make_tree(root)
            sets = discover_game_cache(root)
            by_key = {(s.uid, s.scene, s.map_id): s for s in sets}
            self.assertEqual(
                sorted(by_key),
                [("42", 2, 10000040), ("42", 2, 10000041), ("42", 9, 9), ("7", 3, 5)],
            )
            target = by_key[("42", 2, 10000040)]
            self.assertEqual(target.nav_path, new_nav)
            self.assertEqual(sorted(target.btid_paths), ["Beach", "OpenArea"])
            self.assertEqual(target.prefix, "2_10000040")
            self.assertEqual(target.key, MapKey(2, 10000040))

            btid_only = by_key[("42", 9, 9)]
            self.assertIsNone(btid_only.nav_path)
            self.assertEqual(sorted(btid_only.btid_paths), ["OpenArea"])
            with self.assertRaises(GameCacheFormatError):
                btid_only.to_world_grid()

    def test_summarize_is_stat_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_tree(root)
            sets = discover_game_cache(root)
            target = next(s for s in sets if s.scene == 2 and s.map_id == 10000040)
            summary = target.summarize()
            self.assertEqual(summary["prefix"], "2_10000040")
            self.assertTrue(summary["has_navmesh"])
            self.assertEqual(summary["layer_count"], 2)
            self.assertEqual(
                summary["btid_bytes"],
                sum(p.stat().st_size for p in target.btid_paths.values()),
            )
            self.assertIn("Farmland", summary["missing_layers"])
            self.assertNotIn("OpenArea", summary["missing_layers"])

    def test_missing_root_returns_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(discover_game_cache(Path(tmp) / "missing"), [])

    def test_to_world_grid_loads_synthetic_set(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_tree(root)
            target = next(
                s
                for s in discover_game_cache(root)
                if s.uid == "42" and s.scene == 2 and s.map_id == 10000040
            )
            before = _cache_snapshot(root, target.uid)
            self.assertTrue(before)
            world = target.to_world_grid(SMALL_GRID)
            self.assertEqual(before, _cache_snapshot(root, target.uid))
            self.assertEqual(world.polygon_count, 1)
            self.assertEqual(world.layers["OpenArea"].raw_count, 1)
            self.assertGreater(world.nav_coverage, 0.0)
            self.assertEqual(world.key, MapKey(2, 10000040))
            payload = world.summarize()
            self.assertEqual(payload["polygons"], 1)
            self.assertEqual(payload["layers"]["OpenArea"]["cells"], 1)

            direct = load_game_cache_set(
                target.nav_path,
                target.btid_paths,
                grid=SMALL_GRID,
                key=target.key,
                uid=target.uid,
            )
            self.assertEqual(direct.polygon_count, 1)
            self.assertEqual(direct.uid, "42")


@unittest.skipUnless(REAL_ROOT.is_dir(), f"本机真实缓存不存在: {REAL_ROOT}")
class RealGameCacheTests(unittest.TestCase):
    def test_scene2_cache_is_parsed_read_only(self) -> None:
        sets = discover_game_cache(REAL_ROOT)
        targets = [
            s
            for s in sets
            if s.scene == 2
            and s.map_id in (10000040, 10000041)
            and s.nav_path is not None
            and s.btid_paths
        ]
        if not targets:
            self.skipTest("本机没有完整的 2_10000040 或 2_10000041 导航和地形缓存")
        target = min(targets, key=lambda s: s.map_id)
        before = _cache_snapshot(REAL_ROOT, target.uid)
        world = target.to_world_grid()
        self.assertGreater(len(world.polygons), 0)
        self.assertGreater(world.nav.covered_cells, 0)
        self.assertTrue(
            any(layer.raw_count > 0 for layer in world.layers.values())
        )
        self.assertEqual(world.key, target.key)

        self.assertEqual(before, _cache_snapshot(REAL_ROOT, target.uid))


if __name__ == "__main__":
    unittest.main()

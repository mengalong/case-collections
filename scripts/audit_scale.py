"""从官方训练划分重放两次扩容的筛选过程，核对固定快照，不改写清单。"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
from pyproj import CRS, Geod, Transformer
import rasterio
from rasterio.transform import xy

from case_core.building_metrics import small_buildings
from case_core.oem_data import MULTICITY_TRAIN, PARIS_TEST_TILES
from case_core.scale_data import training
from scripts.oem_scale import Remote, catalog

GEOD = Geod(ellps="WGS84")


def pool(train, members, prefix, seed):
    options = defaultdict(list)
    for tile in sorted(train - set(prefix) - set(PARIS_TEST_TILES)):
        city = tile.rsplit("_", 1)[0]
        if city.lower() in {"houston", "palu", "shanghai"}:
            continue
        if all((tile, k) in members for k in ("images", "labels")):
            options[city].append(tile)
    rng = random.Random(seed)
    cities = sorted(options)
    rng.shuffle(cities)
    for values in options.values():
        rng.shuffle(values)
    return {city: options[city] for city in cities}


def alternate(options, stats, count):
    ranked = {}
    for city, tiles in options.items():
        ordered = [t for t in tiles if t in stats]
        ranked[city] = [sorted(ordered, key=lambda t: -(stats[t]["small"] or 0)), ordered]
    selected = []
    used = set()
    for turn in range(len(stats)):
        for lists in ranked.values():
            tile = next((x for x in lists[turn % 2] if x not in used), None)
            if tile is None:
                continue
            selected.append(tile)
            used.add(tile)
            if len(selected) == count:
                return selected
    raise ValueError("可用候选不足")


def measure(path):
    with rasterio.open(path) as src:
        arr = src.read(1)
        building = (arr == 8) & (src.dataset_mask() != 0)
        if src.crs is None or src.transform.is_identity:
            return {"small": None, "building": int(building.sum())}
        row, col = np.array([src.height // 2] * 2 + [src.height // 2 + 1] * 2), np.array(
            [src.width // 2, src.width // 2 + 1, src.width // 2 + 1, src.width // 2]
        )
        xs, ys = xy(src.transform, row, col, offset="ul")
        lon, lat = Transformer.from_crs(CRS.from_user_input(src.crs), "EPSG:4326", always_xy=True).transform(
            xs, ys
        )
        area = abs(GEOD.polygon_area_perimeter(lon, lat)[0])
    small = small_buildings(building, (0, 0, area))
    return {
        "small": int(small.sum()) if area > 0 and np.isfinite(area) else None,
        "building": int(building.sum()),
    }


def audit(z, remeasure=False):
    train, members = catalog(z)
    first = pool(train, members, MULTICITY_TRAIN, 42)
    new = [
        tiles[-i - 1]
        for i in range(max(map(len, first.values())))
        for tiles in first.values()
        if len(tiles) > i
    ][:150]
    if MULTICITY_TRAIN + tuple(new) != training(200):
        raise ValueError("200 张清单不一致")
    second = pool(train, members, training(200), 1000)
    screened = [
        tiles[i] for i in range(max(map(len, second.values()))) for tiles in second.values() if len(tiles) > i
    ][:1100]
    snapshot = json.loads(Path(__file__).with_name("oem_screening.json").read_text())
    stats = snapshot["stats"]
    if screened != list(stats):
        raise ValueError("候选池不一致")
    if remeasure:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate.tif"
            for tile in screened:
                path.write_bytes(z.read(members[tile, "labels"]))
                if measure(path) != stats[tile]:
                    raise ValueError(f"{tile} 小建筑像素数不一致")
    new = alternate(second, stats, 800)
    if new != snapshot["selected"] or training(200) + tuple(new) != training(1000):
        raise ValueError("1000 张清单不一致")
    print("两次筛选的瓦片编号及顺序与固定清单一致")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--remeasure", action="store_true", help="重新读取 1100 张候选标签统计小建筑像素")
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive or Remote()) as z:
        audit(z, args.remeasure)

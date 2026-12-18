"""兼容桌面 GIS 的成果包，与页面使用同一份 GeoJSON 和投影面积。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import pandas as pd
from .map_updates import archive


def attributes(files, layer):
    return [f["properties"] for f in json.loads(files[layer + ".geojson"])["features"]]


def package(files):
    import fiona

    result = {}
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with pd.ExcelWriter(folder / "attributes.xlsx", engine="openpyxl") as wb:
            for name in ("history", "updated", "changes", "review"):
                features = json.loads(files[name + ".geojson"])["features"]
                rows = attributes(files, name)
                table = pd.DataFrame(rows)
                table.to_excel(wb, index=False, sheet_name=name)
                result[name + ".csv"] = table.to_csv(index=False).encode("utf-8-sig")
                fields = {"id": "str", "area_m2": "float"}
                for row in rows:
                    for k, v in row.items():
                        fields[k] = (
                            "float" if isinstance(v, float) else "int" if isinstance(v, int) else "str"
                        )
                for driver, file in [("GPKG", "buildings.gpkg"), ("ESRI Shapefile", name + ".shp")]:
                    props = {k[:10] if driver != "GPKG" else k: t for k, t in fields.items()}
                    schema = {"geometry": "Unknown" if driver == "GPKG" else "Polygon", "properties": props}
                    with fiona.open(
                        folder / file,
                        "w",
                        driver=driver,
                        crs="EPSG:4326",
                        schema=schema,
                        encoding="UTF-8",
                        **({"layer": name} if driver == "GPKG" else {})
                    ) as dst:
                        for f in features:
                            attrs = {k: f["properties"].get(full) for k, full in zip(props, fields)}
                            dst.write({"geometry": f["geometry"], "properties": attrs})
        for path in folder.iterdir():
            result[path.name] = path.read_bytes()
    return archive({**files, **result})


def stats(files):
    history = attributes(files, "history")
    current = attributes(files, "updated")
    delta = attributes(files, "changes")
    retained = {f["id"] for f in current}
    return [
        {"类别": title, "要素数": len(items), "面积 (㎡)": round(sum(v["area_m2"] for v in items), 2)}
        for title, items in (
            ("历史建筑", history),
            ("本次新增区域", [x for x in delta if x["action"] == "add"]),
            ("本次移除区域", [x for x in delta if x["action"] == "remove"]),
            ("完全移除的历史要素", [x for x in history if x["id"] not in retained]),
            ("更新后建筑", current),
        )
    ]

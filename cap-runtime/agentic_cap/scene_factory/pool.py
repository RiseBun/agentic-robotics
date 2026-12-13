"""Explicit semantic roles, with a rejection ledger for every source XML."""
from pathlib import Path
from .asset_catalog import load_catalog
from .kitchen import prepare

ROOT = Path("third_party/libero-pro/libero/libero/assets")
NV = Path("third_party/nvidia-kitchen")
DEST = dict(plate="on", yellow_plate="on", wooden_tray="on", basket="inside", red_basket="inside")
SMALL = set("akita_black_bowl black_bowl yellow_bowl white_bowl red_bowl red_akita_black_bowl red_ramekin glazed_rim_porcelain_ramekin moka_pot yellow_moka_pot porcelain_mug white_porcelain_mug white_yellow_mug red_coffee_mug white_bottle wine_bottle red_yellow_book black_book yellow_book".split())
LABEL = dict(akita_black_bowl="black bowl", red_akita_black_bowl="red bowl",
             alphabet_soup="alphabet soup can", tomato_sauce="tomato sauce can",
             cream_cheese="cream cheese box", butter="butter box", chocolate_pudding="chocolate pudding box",
             glazed_rim_porcelain_ramekin="ramekin", white_yellow_mug="white and yellow mug")


def label(name):
    if name.startswith("HoneyBottle"):
        return "honey bottle"
    if name.startswith("GlassCup"):
        return "glass cup"
    return LABEL.get(name, name.replace("_", " "))


def inventory():
    for folder in ("stable_hope_objects", "stable_scanned_objects", "turbosquid_objects"):
        for path in sorted((ROOT/folder).glob("*/*.xml")):
            key = path.stem
            if key != path.parent.name:
                role = "component"
            elif key in DEST:
                role = DEST[key]
            elif key in SMALL or (folder == "stable_hope_objects" and key not in ("red_sticker", "bigger_milk", "new_salad_dressing")):
                role = "candidate"
            else:
                role = "fixture_or_unreviewed"
            yield path, key, role
    for path in sorted(NV.glob("*/*/model.xml")):
        key = path.parent.name
        yield path, key, "candidate" if key in {f"GlassCup{i:03}" for i in (6,7,8,25)} | {f"HoneyBottle{i:03}" for i in (2,3,7,9)} else "fixture_or_unreviewed"


def paths():
    return {key:p for p,key,role in inventory() if role in ("candidate","on","inside")}


def resolve(names, out):
    catalog = {}
    files = paths()
    for name in names:
        p = files[name]
        if p.name == "model.xml":
            item = dict(prepare(p, out/f"{name}.xml"), kitchen_mesh=True)
        else:
            item = load_catalog(ROOT, {name: (p, "container" if DEST.get(name) == "inside" else "graspable")})[name]
        item["role"] = DEST.get(name, "candidate")
        catalog[name] = item
    return catalog

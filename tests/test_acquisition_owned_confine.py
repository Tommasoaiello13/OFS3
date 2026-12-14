"""A manifest entry whose file resolves outside the image folder is skipped, never read or imported."""
import json

from conftest import facade_array, jpeg_bytes

from ofs3.acquisition import owned, streetview

SIZE = "640x640"


def entry(pano, saved):
    return {"pano_id": pano, "heading_deg": 10.0, "pitch_deg": 0, "fov_deg": 90, "size": SIZE, "date": "2026-09",
            "filter_verdict": "ok", "saved": saved}


def test_files_outside_the_image_folder_are_skipped_and_counted(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "good.jpg").write_bytes(jpeg_bytes(facade_array(seed=11)))
    (tmp_path / "outside.jpg").write_bytes(jpeg_bytes(facade_array(seed=12)))
    absolute = tmp_path / "absolute.jpg"
    absolute.write_bytes(jpeg_bytes(facade_array(seed=13)))
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"images": [entry("PANO_GOOD", "good.jpg"), entry("PANO_UP", "../outside.jpg"),
                                               entry("PANO_ABS", str(absolute))]}), encoding="utf-8")
    data = tmp_path / "data"
    report = owned.import_manifest(manifest, images, data, heading_reference="true_north")
    assert report["imported"] == 1 and report["skipped"] == {"file_outside_image_dir": 2}
    records = [r for r in streetview.read_ledger(data) if r.get("kind") == "owned_import"]
    assert [r["pano_id"] for r in records] == ["PANO_GOOD"]
    assert records[0]["path"] == str((images / "good.jpg").resolve())


import rasterio
import json

path = "data/gems-geodawn-numerical-features.tif"

with rasterio.open(path) as src:
    metadata = {
        "crs": str(src.crs),
        "width": src.width,
        "height": src.height,
        "resolution": src.res,
        "descriptions": src.descriptions,
        "band_tags": {
            str(i): src.tags(i)
            for i in range(1, src.count + 1)
        },
        "dataset_tags": src.tags(),
    }

print(json.dumps(metadata, indent=2, default=str))


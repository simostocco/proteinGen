"""Read hash-bound coordinate sources for the accepted split."""

import gzip
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .certified_unified import file_sha


class CoordinateReader:
    def __init__(self, external):
        self.external = external
        self.checked = set()
        self.group = lru_cache(maxsize=4)(self.group)
        self.small = lru_cache(maxsize=4)(self.small)

    def check(self, path):
        if path in self.checked:
            return path
        path = str(Path(path).resolve())
        if path not in self.external:
            raise ValueError("untracked coordinate source")
        if path not in self.checked:
            if file_sha(path) != self.external[path]:
                raise ValueError("coordinate source hash mismatch")
            self.checked.add(path)
        return path

    def group(self, path, index):
        return (
            pq.ParquetFile(path)
            .read_row_group(index, columns=["selected_calpha_coordinates"], use_threads=False)
            .column(0)
            .to_pylist()
        )

    def small(self, path):
        return json.load(gzip.open(path, "rt"))

    def read(self, row):
        path = self.check(row["coordinate_path"])
        i = int(row["coordinate_row"])
        if row["coordinate_kind"] == "legacy_cache":
            f = pq.ParquetFile(path)
            offset = 0
            for k in range(f.num_row_groups):
                n = f.metadata.row_group(k).num_rows
                if i < offset + n:
                    return np.asarray(json.loads(self.group(path, k)[i - offset]), dtype=np.float64)
                offset += n
            raise ValueError("coordinate row missing")
        if row["coordinate_kind"] not in ["priority_v3", "regression_v3"]:
            raise ValueError("coordinate kind")
        return np.asarray([x["ca"] for x in self.small(path)["observations"][i]["residue_mapping"]], dtype=np.float64)

    def stream(self, rows):
        by = {}
        for row in rows:
            by.setdefault(self.check(row["coordinate_path"]), []).append(row)
        for path, items in sorted(by.items()):
            if items[0]["coordinate_kind"] == "legacy_cache":
                wanted = {int(x["coordinate_row"]): [] for x in items}
                for x in items:
                    wanted[int(x["coordinate_row"])].append(x)
                offset = 0
                for b in pq.ParquetFile(path).iter_batches(
                    batch_size=64, columns=["selected_calpha_coordinates"], use_threads=False
                ):
                    for j, v in enumerate(b.column(0)):
                        if offset + j in wanted:
                            x = np.asarray(json.loads(v.as_py()), dtype=np.float64)
                            for row in wanted[offset + j]:
                                yield row, x
                    offset += len(b)
            else:
                for row in items:
                    yield row, self.read(row)

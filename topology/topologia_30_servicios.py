#!/usr/bin/env python3
from pathlib import Path


SERVER_PLAN = [
    # s8 — cluster principal (12 servidores)
    ("srv1",  "s8",  "148.228.16.10/24"),
    ("srv2",  "s8",  "148.228.16.11/24"),
    ("srv3",  "s8",  "148.228.16.12/24"),
    ("srv4",  "s8",  "148.228.16.13/24"),
    ("srv5",  "s8",  "148.228.16.14/24"),
    ("srv6",  "s8",  "148.228.16.15/24"),
    ("srv7",  "s8",  "148.228.16.16/24"),
    ("srv8",  "s8",  "148.228.16.17/24"),
    ("srv9",  "s8",  "148.228.16.18/24"),
    ("srv10", "s8",  "148.228.16.19/24"),
    ("srv11", "s8",  "148.228.16.20/24"),
    ("srv12", "s8",  "148.228.16.21/24"),
    # distribuidos en 10 switches (22 servidores, sin switches lentos)
    ("srv13", "s3",  "148.228.16.22/24"),
    ("srv14", "s3",  "148.228.16.23/24"),
    ("srv15", "s3",  "148.228.16.24/24"),
    ("srv16", "s3",  "148.228.16.25/24"),
    ("srv17", "s5",  "148.228.16.26/24"),
    ("srv18", "s5",  "148.228.16.27/24"),
    ("srv19", "s9",  "148.228.16.28/24"),
    ("srv20", "s9",  "148.228.16.29/24"),
    ("srv21", "s9",  "148.228.16.30/24"),
    ("srv22", "s9",  "148.228.16.31/24"),
    ("srv23", "s12", "148.228.16.32/24"),
    ("srv24", "s12", "148.228.16.33/24"),
    ("srv25", "s15", "148.228.16.34/24"),
    ("srv26", "s15", "148.228.16.35/24"),
    ("srv27", "s18", "148.228.16.36/24"),
    ("srv28", "s18", "148.228.16.37/24"),
    ("srv29", "s20", "148.228.16.38/24"),
    ("srv30", "s20", "148.228.16.39/24"),
    ("srv31", "s23", "148.228.16.40/24"),
    ("srv32", "s23", "148.228.16.41/24"),
    ("srv33", "s25", "148.228.16.42/24"),
    ("srv34", "s25", "148.228.16.43/24"),
]


def write_http_content(root_dir):
    root = Path(root_dir)
    (root / "api").mkdir(parents=True, exist_ok=True)
    (root / "downloads").mkdir(parents=True, exist_ok=True)
    (root / "media").mkdir(parents=True, exist_ok=True)
    files = {
        "index.html": "<html><body><h1>Index</h1></body></html>\n",
        "news.html": "<html><body><h1>News</h1></body></html>\n",
        "catalog.html": "<html><body><h1>Catalog</h1></body></html>\n",
        "api/status.json": '{"status":"ok"}\n',
        "media/banner.txt": "banner\n" * 64,
        "downloads/report.txt": "report\n" * 2048,
        "downloads/blob.txt": "blob\n" * 8192,
        # Cola pesada de tamanos (elefantes y ratones): en redes reales unos
        # pocos flujos grandes (descargas/streaming) cargan la mayoria de los
        # bytes. Estas descargas TCP grandes ademas dan la asimetria realista
        # servidor->cliente (bajada dominante).
        "downloads/file_100k.bin": "x" * (100 * 1024),
        "downloads/file_1m.bin": "x" * (1024 * 1024),
        "downloads/file_5m.bin": "x" * (5 * 1024 * 1024),
    }
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

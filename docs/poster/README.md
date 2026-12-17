# Poster (A3)

`poster.html` is the A3 portrait poster; `build/poster.pdf` is printed from it.

```bash
PYTHONPATH=src python docs/poster/make_figures.py   # figures -> docs/poster/build/
powershell -File docs/poster/build_pdf.ps1          # build/poster.pdf via headless Edge
```

`make_figures.py` needs the local SoccerNet `test` split (`../data/test`), the checkpoints
(`checkpoints/e2_best.pt`, `checkpoints/yolo11n.pt`) and the evaluation reports listed in
[evaluation](../evaluation.md). Without Edge, open `poster.html` in Chrome and print to
PDF with paper size A3, margins none, background graphics on.

`build/` is not in Git: it contains SoccerNet frames, and like the rest of the repository
we keep dataset images out of Git. All numbers on the poster come from `docs/evaluation.md`.

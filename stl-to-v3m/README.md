# STL to V3M

A small local app that turns an STL mesh into a Vectric V3M relief for VCarve Desktop or Aspire. Sizes are millimetres. The STL is assumed to already be in millimetres, and this version does not convert to inches.

The preview is the height field that gets written: one height per cell, not the raw triangles. Empty cells are the base (height 0).

## Run

From this folder, with Python 3.10 or newer:

```bash
python3 -m pip install -r requirements.txt
python3 app.py
```

On Windows, `py -3` works in place of `python3`. The app prints a local address, usually http://127.0.0.1:8765, and opens it in a browser. It stays on this machine. There is no account and no upload.

In the page:

1. Open an STL (binary or ASCII). You can also drop the file on the preview.
2. Choose which face is up. Tilt about X and about Y in whole degrees, then a quarter-turn about Z.
3. Set width or height in mm. The other one follows, so proportions stay locked. Depth scales Z on its own.
4. Set the resolution (cells across the longest side). It starts at 200 and will not go past 400.
5. Set the zero plane, in mm above the lowest point. 0 keeps the full model height. Anything below the plane is dropped.
6. Export V3M. The file is the same grid as the preview.

Opening an STL, rebuilding the preview, and writing the V3M each show a progress bar that advances while that step is running.

Changing the face, either tilt, or the quarter-turn sets the size and the zero plane back to the whole oriented model.

Moving the zero plane reuses the height grid already built for that view, so it does not walk the triangles again. Changing the face, a tilt, the quarter-turn, the size, the depth, or the resolution does build the grid again. That first build is quicker than before, and the heights are unchanged.

The readout **X · Y · Z** is the relief in the file: footprint in X and Y, and the tallest cell above the zero plane.

Without the page, a 10 mm pyramid can be written from the command line:

```bash
python3 app.py --demo pyramid.v3m --resolution 32
python3 app.py --export model.stl model.v3m --width 120 --depth 8
```

`--height` is used only when `--width` is omitted. `--face` is `+Z`, `-Z`, `+X`, `-X`, `+Y` or `-Y`. `--tilt-x` and `--tilt-y` are whole degrees, applied after the face is up and before the quarter-turn. `--turn` is 0, 90, 180 or 270. `--zero` is millimetres above the lowest point.

Checks:

```bash
python3 -m unittest discover -s tests -v
```

## Windows, with nothing else installed

The shareable program is one file, `stl-to-v3m.exe`. It opens this same page and writes the same V3M. No Python install is required.

Download:

https://github.com/veryzer/QuestRocketeer/releases/download/stl-to-v3m-windows/stl-to-v3m.exe

Double-click it. A console window stays open and the browser opens the page. Close the console window to stop. Windows may say it protected your PC, because the file is not signed. Choose More info, then Run anyway.

The same file is also attached to the pull request's Windows build as a downloadable artifact.

To build that exe on a Windows PC, from this folder:

```bat
py -3 -m pip install -r requirements.txt pyinstaller
py -3 -m PyInstaller --noconfirm --clean --onefile --name stl-to-v3m --add-data "web;web" app.py
```

The program is written to `dist\stl-to-v3m.exe`.

## How export works

After the face is up, the mesh is rotated about X, then about Y, then the quarter-turn about Z. Positive X is the same direction as choosing +Y at 90°. Positive Y is the same direction as choosing −X at 90°. The mesh is then shifted so its lowest point is Z = 0. Width or height sets one uniform XY scale. Depth sets a separate Z scale. The zero plane then cuts off everything below it.

The mesh is rasterized onto a regular grid. Each cell stores the maximum Z of the surface above the plane, in mm. Samples are the centres of a 2×2 split of the cell, plus every vertex, so a peak between centres is kept. A cell with no surface is 0.

That grid is what the preview draws and what the V3M file contains.

## Why the earlier exports imported empty

James imported files from the first two writers into VCarve Desktop. Each one showed up in the Clipart browser and then imported as an empty component.

The browser only needs a valid OLE file and `PreviewData/Preview3D_PNG`. Those previews were real PNGs, so the files were listed. The heights were in streams this app invented (`ReliefData/Relief`, then an uncompressed `rlfModelRelief` object). VCarve does not read either of those.

A real clipart file, `Rectangular_0.5.v3m`, uses a different stream. `ReliefData/ViewData` is a `uint32` byte count followed by zlib. Inflated, it is a float32 minimum, a float32 maximum, then one little-endian `uint16` per pixel. In that file the grid is 2000 by 2000. Code 0 is the ground and code 65001 (`0xFDE9`) is the rectangle, whose height is the float32 maximum (about 3.175 mm). The pixel counts and the millimetre size live in `VersionData/Version`, not in the height block. The outline is `VectorData/Boundary`.

## What the file contains now

Lengths stay millimetres, with no division by 25.4. Use a millimetre job in VCarve.

- `ReliefData/ViewData` is the zlib block above. Code 0 is height 0 and code 65001 is the tallest cell. Row 0 is minimum Y. Column 0 is minimum X.
- `VersionData/Version` records the pixel counts and the width and height in mm. The relief is centred on the origin, the same way the sample's 30 mm square is centred.
- `VectorData/Boundary` is a four-sided rectangle around that size.
- `PreviewData/Preview3D_PNG` is a greyscale picture of this grid, white at the tallest cell. That is the clipart thumbnail.

**VCarve has not been run on this writer.** The tests check the stream names, the zlib block, the 65001 full-scale code, and that a grid comes back within one code of the original. Two things this one flat sample cannot prove: whether a slope should be divided by 65535 instead of 65001 (that would make heights about 1% low), and whether row 0 is the top of the job rather than the bottom.

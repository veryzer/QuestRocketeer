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
2. Choose which face is up, then a quarter-turn about Z.
3. Set width or height in mm. The other one follows, so proportions stay locked. Depth scales Z on its own.
4. Set the resolution (cells across the longest side). It starts at 200 and will not go past 400.
5. Set the zero plane, in mm above the lowest point. 0 keeps the full model height. Anything below the plane is dropped.
6. Export V3M. The file is the same grid as the preview.

Changing the face or the quarter-turn sets the size and the zero plane back to the whole oriented model.

The readout **X · Y · Z** is the relief in the file: footprint in X and Y, and the tallest cell above the zero plane.

Without the page, a 10 mm pyramid can be written from the command line:

```bash
python3 app.py --demo pyramid.v3m --resolution 32
python3 app.py --export model.stl model.v3m --width 120 --depth 8
```

`--height` is used only when `--width` is omitted. `--face` is `+Z`, `-Z`, `+X`, `-X`, `+Y` or `-Y`. `--turn` is 0, 90, 180 or 270. `--zero` is millimetres above the lowest point.

Checks:

```bash
python3 -m unittest discover -s tests -v
```

## How export works

After the face and the quarter-turn, the mesh is shifted so its lowest point is Z = 0. Width or height sets one uniform XY scale. Depth sets a separate Z scale. The zero plane then cuts off everything below it.

The mesh is rasterized onto a regular grid. Each cell stores the maximum Z of the surface above the plane, in mm. Samples are the centres of a 2×2 split of the cell, plus every vertex, so a peak between centres is kept. A cell with no surface is 0.

That grid is what the preview draws and what the V3M file contains.

## V3M format assumptions

V3M is Vectric's proprietary clipart format. Public file surveys (Filext, TrID) describe the common container, not a full height-grid specification. These notes are the assumptions this writer uses. **Nothing here was checked by importing a file into VCarve or Aspire.**

Confirmed in public sources:

- Most `.v3m` files are OLE compound files (MS-CFB). They start with `D0 CF 11 E0 A1 B1 1A E1`.
- The sections are named `ReliefData`, `VectorData`, `VersionData` and `PreviewData`.
- Vectric's help says an imported V3M becomes one component, at the size stored in the file.

Taken from public notes on Aspire `.crv3d` jobs, which use the same kind of container (PowerWhittle `re/SPEC.md`). Those names may not be what a V3M reader expects:

- `VersionData/Version`
- `VectorData/MaterialSize`, with the observed prefix `uint32 8`, two zero bytes, then six little-endian float64 bounds
- `PreviewData/Preview3D_PNG`, a greyscale thumbnail

Assumed, and not published as the V3M layout:

- `ReliefData/Relief` is a plain little-endian grid, version `uint32 1`, then `uint32` width and height in cells, then three `float64` sizes in mm (X, Y, max Z), then `float32` heights. Row 0 is minimum Y, column 0 is minimum X. Index `y * nx + x`. 0 is the base.
- `VersionData/Version` is two `uint32` values: record version 1, then units code 1 for millimetres.
- `MaterialSize` places the relief from `(0, 0, 0)` to `(width, height, depth)` mm, base at Z = 0. Aspire *jobs* have been seen with Z max at 0 and Z min at minus the stock thickness. A component may not use that.
- No outline vectors are written. A real clipart file may require them.
- Heights are not encrypted or compressed.

### Risks if VCarve rejects the file or sizes it wrong

- Commercial `.v3m` / `.3dclip` height data inspected in public has looked encrypted or compressed. A plain grid may not import.
- Stream names inside the four sections are guessed from `.crv3d` jobs, not from a V3M sample.
- Lengths are written in millimetres, on purpose, with no division by 25.4. If the importer treats every length as inches, the part comes in 25.4 times too big and too tall.
- Row order, the base value, and whether heights are `float32` or `float64` are not confirmed. Y might be mirrored.
- Z in `MaterialSize` starts at 0 and goes up. If VCarve expects the top of the material at Z = 0, the relief may sit on the wrong side of the modelling plane.

The unit tests open the file with `olefile`, check the compound-file signature and the four streams, and check that the relief header and grid round-trip. That does not mean VCarve can import it.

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

Opening an STL, rebuilding the preview, and writing the V3M each show a progress bar that advances while that step is running.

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

## Why the first export imported empty

James imported a file from the first writer into VCarve Desktop. It showed up in the Clipart browser and then imported as an empty component.

The browser only needs a valid OLE file and `PreviewData/Preview3D_PNG`. That preview was a real PNG, so the file was listed. The heights were a plain float grid in a stream this app invented, `ReliefData/Relief`. VCarve does not read that stream.

A public Aspire job (Vectric's "Sweet Dreams" project file, a `.crv3d` compound file of the same kind) keeps each component's heights in `ModelObjects/ObjectData`, in an object named `rlfModelRelief`. There is no `Relief` stream. In that file the bytes after the name are a proprietary block: type field 5, then the bytes `38 96 fc 8a`, then a payload that uses every byte value about equally. It is not zlib, zstd, brotli or lz4, and it is not a repeating mask. PowerWhittle's public notes call `.v3m` / `.3dclip` height data encrypted. This app does not invent a cipher.

The same job's `VectorData/MaterialSize` starts `uint32 8`, bytes `00 01`, then six float64 bounds. Z runs from minus the thickness up to 0. That job's numbers are inches because the job was set up in inches (13 × 6 × 0.75). There is no units flag in the record. A part that was merely in the wrong units would still be visible, about 25.4 times off, so the empty import was not the inch scale and not the Y direction.

## What the file contains now

Lengths stay millimetres, with no division by 25.4. Use a millimetre job in VCarve. The same grid is stored in three places:

- `ModelObjects/ObjectData` and `ReliefData/rlfModelRelief` hold the same `rlfModelRelief` object: pixel size, size in mm, float32 heights, and an opaque mask (every pixel 255). A Vectric relief with no opaque pixels draws nothing. Codec field 0 means this uncompressed grid. Vectric's own files use codec 5, which this writer does not emit.
- `ReliefData/Relief` is the plain header plus the same float32 grid, so the grid can be read back without the object wrapper. Row 0 is minimum Y. Column 0 is minimum X. 0 is the base.
- `MaterialSize` uses the public prefix. Z runs from `-depth` to 0, matching the modelling plane in the sample job (top of the stock at 0).
- `PreviewData/Preview3D_PNG` is a greyscale picture of this grid, white at the tallest cell. That is the clipart thumbnail.
- `VersionData/Version` is two `uint32` values (1, 1) and is not a Vectric license record.

**VCarve has not been run on this layout.** The structural tests check the streams, the object name, the opaque mask, the Z bounds, and that the grid round-trips. If VCarve only accepts codec 5, the component can still come in empty. That is the remaining risk, and it is the thing to retest.

# <img src="logo.svg" width="36" alt=""> TextureBridge

Converts Substance 3D files to [TextureCraft](https://github.com/storytold/texturecraft). A desktop app shows what each part becomes and lets you choose what to convert. **Painter projects convert without Substance 3D Painter.**

> **Beta.** This is version 0.1.1. It works on the projects it was tested with, but yours may contain something new. Your files are only read, so nothing can happen to them. Please [report](https://github.com/ImRyuma/TextureBridge/issues) what looks wrong.

| From | To | Needs Painter |
|---|---|---|
| `.spp` Painter project | `.tcraft` project: mesh, baked maps, layers, folders, masks, blend modes, anchors | No |
| `.sbsar` material or texture | `.tcmat` smart material, one image per channel at the settings you choose | Yes |
| `.sbsar` mask filter | `.tcmask` smart mask with editable effects, when an exact equivalent exists | Yes |

![The project screen](docs/project.png)

![The Substance archive screen](docs/sbsar.png)

## Install

You need TextureCraft 0.7 or later.

1. Download the file for your system from the [releases](https://github.com/ImRyuma/TextureBridge/releases):

   | System | File |
   |---|---|
   | Windows | `TextureBridge-windows-x64.exe` |
   | Windows on ARM (Snapdragon X Elite and X Plus) | `TextureBridge-windows-arm64.exe` |
   | Linux (x64) | `TextureBridge-linux-x64.tar.gz` |
   | Linux on ARM (Ubuntu 24.04 or as recent) | `TextureBridge-linux-arm64.tar.gz` |

   They are not signed, so Windows may ask you to confirm the first start.
2. Open TextureBridge and drop a file on it.

Projects saved by Painter from 2021 to 12.2 were tested. Conversions were tested on Windows x64. On the other systems, the automatic builds check that the app starts and that its tests pass. Existing files are never overwritten.

The app speaks English, French, Spanish, German, Italian, Brazilian Portuguese, Russian, Japanese, Korean and Simplified Chinese. Corrections to `lang/*.json` are welcome.

## With or without Painter

A Painter project holds the recipe of every layer, and the finished textures as Painter last computed them. TextureBridge computes the layers again from their recipes, then compares the result with the finished textures.

- **Without Painter** (default): the result looks like the finished textures, and Painter never starts. TextureBridge computes fills, images, folders, masks, brush strokes, blend modes and about twenty filters by itself. It cannot compute smudge strokes, brushes made of a Substance, procedural Substances (noises, generators, smart material patterns) and baked lighting. What such layers add is merged into one layer called "Painter result", and the app lists them after the conversion.
- **With Painter** 12, if it is installed: Painter renders every layer. This keeps the most layers separate, but takes longer. Close Painter first; its window opens during the conversion, leave it alone. It works on a temporary copy of your file.

`.sbsar` files hold a program that only Adobe's engine can run, so they always need Painter.

## What to expect

**Editable** parts keep their settings in TextureCraft: solid fills, image fills, folders, opacity, blend modes, masks, levels, filters that change each gray on its own, and the community filter Furbrush. **Pixels** look the same but lose their settings: Substance materials, generators, blurs and other filters that look at neighboring pixels. The app shows which is which before you convert, and checks the mask filters against the real pixels while it converts.

Without Painter, a real character with 13 texture sets, most of them at 4096 px, took about 2 minutes 30 on a laptop and up to 4 GB of memory. On its UV islands, colors, roughness and metallic differ from the textures Painter saved by 1/255 or less on average. Small projects take seconds, and the five sample projects that come with Painter convert too. With Painter, the same character differs by up to 3/255 on average. Heights and normals can differ more, see the limits.

### Limits

- UDIM projects: each texture set becomes one merged layer.
- Material layering: only the first layer stack of a texture set is converted.
- A layer whose blend mode TextureCraft computes differently keeps its mask and opacity, but its color is fixed to what is below it now. Heights beyond the -1 to 1 range are clamped, which shows with Color burn, Divide and Vivid light.
- Very fine height noise can give slightly different normals. So can blend modes made for colors (add, exclusion, tint…) on the normal channel.
- Brush strokes become pixels in a paint layer. Computed strokes can be slightly off at the ends of strokes and on sharp edges; the "Painter result" layer corrects visible differences.
- Without Painter, the project must hold its finished textures. If a layer looks wrong, open the project in Painter and save it again first.
- `.sbsar` files that read the shape of the model (generators, edge wear) cannot become a file. Neither can filters that look at neighboring pixels. In a project, their result is kept as pixels.

## Command line

```
pip install -r requirements.txt
python convert.py project.spp -o output_folder
```

Add `--with-painter` to let Painter compute the layers. On Windows, `convert.bat` converts the files dropped on it. `python app.py` starts the app from source.

## Development

- `spp_file.py` reads an `.spp`: document, images, mesh, finished textures. `spp_project.py` lists its layers.
- `spp_offline.py` computes the layers and converts without Painter, with `spp_stack.py` (blending), `spp_brush.py` (strokes) and `spp_effects.py` (fills and filters).
- `spp2tcraft.py` writes the `.tcraft` file, and converts with Painter over its remote scripting port.
- `sbsar2tc.py`: Substance archives, rendered by Painter on a plain square.
- `app.py`, `ui.html`, `lang/`: the app, a [pywebview](https://pywebview.flowrl.com) window.
- `python test_spp2tcraft.py` and the other `test_*.py` files run the checks. They do not need Painter.
- `build.bat` builds the Windows program. GitHub Actions builds all of them and adds them to a release when a `v*` tag is pushed.

## License

[MIT](LICENSE). TextureBridge is an independent project. It is not affiliated with or endorsed by Adobe or the makers of TextureCraft. Substance 3D Painter is a trademark of Adobe.

# <img src="logo.svg" width="36" alt=""> TextureBridge

Converts Substance 3D files to [TextureCraft](https://github.com/storytold/texturecraft). A desktop app shows what each part becomes and lets you choose what to convert. **Painter projects convert without Substance 3D Painter.**

> **Beta.** This is version 0.2.0. It works on the projects it was tested with, but yours may contain something new. Your files are only read, so nothing can happen to them. Please [report](https://github.com/ImRyuma/TextureBridge/issues) what looks wrong.

| From | To | Needs Painter |
|---|---|---|
| `.spp` Painter project | `.tcraft` project: mesh, baked maps, layers, folders, masks, blend modes, anchors | No |
| `.sbsar` material or texture | `.tcmat` smart material, one image per channel at the settings you choose | Yes |
| `.sbsar` mask filter | `.tcmask` smart mask with editable effects, when an exact equivalent exists | Yes |
| `.spsm` smart material | `.tcmat` smart material with its layers, masks and filters, and a `.tcraft` beside it when it has anchor points | No |
| `.sppr` brush | `.tcmat` smart material that holds the brush, and `.tcbrush` files | No |

![The project screen](docs/project.png)

After a conversion, the app lists what could not stay editable:

![The result of a conversion](docs/done.png)

`.sbsar` archives have their own screen, with the settings of the material:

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
2. Open TextureBridge and drop a file on it. For a project, it shows the Painter that created it and the one that saved it last, its date, size, texture sets, layers and resolutions.

Projects saved by Painter from 2021 to 12.2 were tested. Conversions were tested on Windows x64. On the other systems, the automatic builds check that the app starts and that its tests pass. Existing files are never overwritten.

The app speaks English, French, Spanish, German, Italian, Brazilian Portuguese, Russian, Japanese, Korean and Simplified Chinese. Corrections to `lang/*.json` are welcome.

## With or without Painter

A Painter project holds the recipe of every layer, and the finished textures as Painter last computed them. TextureBridge computes the layers again from their recipes, then compares the result with the finished textures.

- **Without Painter** (default): the result looks like the finished textures, and Painter never starts. TextureBridge computes fills, images, folders, masks, blend modes, filters, baked lighting, generators, brush and smudge strokes, brushes made of a Substance and most procedural Substances (noises, grunges, materials, fur) by itself. On 177 real projects, 98.8% of the 10,005 visible layers could be computed. The others mostly use a few Substances that do not match Painter exactly, particle or ribbon brushes, or a texture set that is not on the mesh. What such layers show goes into one layer called "Painter result", and the app lists them after the conversion. The layers themselves stay in their place, hidden, with the masks and channels that could be computed.
- **With Painter** 12, if it is installed: Painter renders every layer. This keeps the most layers separate, but takes longer. Close Painter first; its window opens during the conversion, leave it alone. It works on a temporary copy of your file.

`.sbsar` files hold a program that only Adobe's engine can run, so they always need Painter.

## What to expect

**Editable** parts keep their settings in TextureCraft: solid fills, image fills, folders, opacity, blend modes, masks, levels, filters that change each gray on its own, and the community filter Furbrush. **Pixels** look the same but lose their settings: Substance materials, generators, blurs and other filters that look at neighboring pixels. The app shows which is which before you convert, and checks the mask filters against the real pixels while it converts.

Without Painter, a real character with 13 texture sets, most of them at 4096 px, took about 3 minutes 20 on a laptop and about 3 GB of memory. On its UV islands, colors, roughness and metallic differ from the textures Painter saved by 1/255 or less on average. Small projects take seconds, and the five sample projects that come with Painter convert too. With Painter, the same character differs by up to 3/255 on average.

### Masks

Without Painter, every action of a mask becomes an effect of its own in TextureCraft, in the same order, with its name, blend mode and opacity. Actions switched off in Painter are there too, hidden.

| In Painter | In TextureCraft |
|---|---|
| Paint | Paint, with its own strokes only: paint on, or erase |
| Solid fill, image fill | The same fill, with its projection |
| Anchor point, and a fill that reads one | The same, live, with its levels, when the layer of the anchor point is shown |
| Levels, invert, clamp, contrast, histogram scan, gradient, threshold, smoothstep, blur, Furbrush | The same settings, when they give the same pixels |
| Light generator, a generator that only reads the ambient occlusion | A live generator on the baked maps |
| Anything else that can be computed (other generators, patterns, bevel, outline...) | A Paint effect with the pixels of that action, which keeps its blend mode when TextureCraft blends alike |
| What cannot be computed | An empty, hidden Paint effect that holds the place, and a warning |

A filter kept as pixels covers what is below it: hide it to see changes made there. A blend mode that goes over white or under black gets a "Clamp" effect after it, because TextureCraft only limits the mask at the end. With Painter, a mask is one Paint effect, with only the filters on top of it live.

### Brushes

The hidden layer "Painter brushes" of a converted project, smart material or brush holds each brush as a Path effect, with its image, settings and colors: edit the path, then take the Paint tool. A brush that changes at random becomes four. TextureCraft has one value per channel in a brush, so a brush made of a material keeps its mean colors and the shape of its relief. Particle and ribbon brushes are not converted.

TextureCraft loses the anchor points of a smart material when it loads it. They work in the `.tcraft`: open it and reimport your mesh.

### Limits

- An image fill in a mask holds no more texels than the texture set shows, and becomes pixels once the masks of a project hold 2 GB of images in TextureCraft's memory.
- UDIM projects: the UV tiles lie side by side in one image. A texture set with more than 64 million pixels in all (four tiles of 4096 px) becomes one merged layer, as every UDIM texture set does with Painter.
- Material layering: only the first layer stack of a texture set is converted.
- When a channel of a folder cannot look the same in TextureCraft, that channel is flattened into a layer above the folder. The other channels stay editable in the folder.
- Fur brushes, hundreds of smudge strokes and many UV tiles take minutes. Every core is used, the graphics card too on Windows, and up to 8 GB of memory for the heaviest projects.
- A layer whose blend mode TextureCraft computes differently keeps its mask and opacity, but its color is fixed to what is below it now. Heights beyond the -1 to 1 range are clamped, which shows with Color burn, Divide and Vivid light.
- TextureCraft softens the finest height details in its normals. A layer "Painter height detail" on the Normal channel, on top of the stack, makes up for it. It does not follow later changes of the height: hide it if you repaint the height.
- Brush strokes become pixels in a paint layer. Computed strokes can be slightly off at the ends of strokes and on sharp edges; the "Painter result" layer corrects visible differences.
- User channels of TextureCraft are gray. Without Painter, a user channel in color becomes three: the red part takes its place, the green and blue parts come after the others. With Painter, only the red part is kept.
- A folder with effects of its own is merged into one layer; its layers stay in a hidden folder beside it.
- Without Painter, the project must hold its finished textures. If a layer looks wrong, open the project in Painter and save it again first.
- `.sbsar` files that read the shape of the model (generators, edge wear) cannot become a file. Neither can filters that look at neighboring pixels. In a project, their result is kept as pixels.

## Command line

```
pip install -r requirements.txt
python convert.py project.spp brush.sppr material.spsm -o output_folder
```

Add `--with-painter` to let Painter compute the layers. On Windows, `convert.bat` converts the files dropped on it. `python app.py` starts the app from source.

## Development

- `spp_file.py` reads an `.spp`: document, images, mesh, finished textures. `spp_project.py` lists its layers.
- `spp_offline.py` computes the layers and converts without Painter, with `spp_stack.py` (blending), `spp_brush.py` (strokes), `spp_effects.py` (fills and filters), `spp_generators.py` (mask generators), `spp_graph.py` (the graph inside a .sbsar), `spp_fxmap.py` (its patterns) and `spp_shapes.py` (its texts and drawings, with `spp_cff.py` for .otf fonts). `spp_recover.py` finds strokes that cannot be computed in the finished textures.
- `spp_masks.py`, `spp_contents.py`, `spp_folders.py`, `spp_fills.py`, `spp_filters.py` and `spp_twins.py` turn masks, layer contents, folders, projections, filters and generators into TextureCraft layers and effects.
- `strokes.c`, `patterns.c` and `pixels.c` do the longest computations, through `spp_strokes.py`, `spp_fxmap.py` and `spp_pixels.py`. `python build_strokes.py` builds them; without them numpy does the same, slower. On Windows, `gpu.c` and `strokes.hlsl` draw large strokes on the graphics card through `spp_gpu.py`, with Direct3D 11; set `TEXTUREBRIDGE_NO_GPU=1` to leave it alone. `spp_apart.py` draws the variants of a brush in several processes.
- `spp2tcraft.py` writes the `.tcraft` file, and converts with Painter over its remote scripting port.
- `spp_presets.py`: brushes and smart materials of Painter.
- `sbsar2tc.py`: Substance archives, rendered by Painter on a plain square.
- `app.py`, `ui.html`, `lang/`: the app, a [pywebview](https://pywebview.flowrl.com) window.
- `python test_spp2tcraft.py` and the other `test_*.py` files run the checks. They do not need Painter.
- `build.bat` builds the Windows program. GitHub Actions builds all of them and adds them to a release when a `v*` tag is pushed.

## License

[MIT](LICENSE). TextureBridge is an independent project. It is not affiliated with or endorsed by Adobe or the makers of TextureCraft. Substance 3D Painter is a trademark of Adobe.

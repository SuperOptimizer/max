# layers

Looks into an unwrapped scroll through the layers of its CT scan, to look for ink without a net or with one laid over it. It streams everything from [dl.ash2txt.org](https://dl.ash2txt.org/community-uploads/forrest/): the scan, the surface and the ink pictures, only the pieces in view. The graphics card cuts the layers and blends them (Vulkan; on a Mac through MoltenVK).

## Build and run

**Mac** (Apple chip or Intel):

    brew install molten-vk vulkan-headers
    cd layers && make
    ./layers

**Windows:** with `mcc.exe` of [microc](https://github.com/SuperOptimizer/microc) and the folder `include` of [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers):

    MCC=.../mcc.exe VK=.../Vulkan-Headers/include sh win.sh

**Linux:** `make` builds it without a window; it then only makes pictures (`--shot`). Needs libcurl's and Vulkan's headers.

## Use

| | |
|---|---|
| Drag, wheel, pinch | move, nearer and farther; two fingers on a trackpad move |
| Right button | tilts in Volumetric |
| 1 to 9, 0 | the ten ways to blend |
| `[` `]` | layers in front; with shift: behind |
| space, B | hides the ink while held; blinks it |
| C, A, I, R, S | composite on or off, brightness by itself, invert, flat or as in the scroll, save the picture |
| double click on a slider | sets it back |

**Blending:** Maximum, Mean, Minimum, Median, Alpha, Beer-Lambert, Volumetric, Relief, Peak (brightest less the mean), Mid-grey. The settings follow those of VC3D, so numbers carry over; the code is our own.

**Ink over it:** the ink pictures of the nets that read this unwrap, with opacity, colour and a window of strength. They are answers of nets, not checked ink. Small squares without colour inside strong ink are places that the nets did not read.

**Bridged ground:** where the file of the surface tells its grades (a fourth channel, `grade`: 0 none, 1 bridged, 2 likely, 3 trusted), ground that was drawn across between followed places is tinted blue; a switch takes the tint away. Holes stay open.

**Reserved parts** (names with RESERVED) are the top thirds that the Vesuvius Challenge holds back. They are to look at only: nothing seen there may teach a net.

    layers [--scroll PHerc0172 | --seg volcomp/SCROLL/segments/NAME] [--at X,Y | --sheet s020] [--zoom Z]
           [--surface FILE.sfc] [--net NAME] [--set NAME=VALUE].. [--gpu N] [--list] [--mb MEMORY]
           [--shot FILE.png [--size WxH] [--wait SECONDS] [--bench N]]

`--surface` shows a surface on this disk in place of the published one of that unwrap (same rows and columns), say after a repair. `--at` counts pixels of 18.724 um from the outer end and the upper edge, as in the ink pictures. `--help` lists the settings. What was fetched is kept in `~/Library/Caches/layers` or `%LOCALAPPDATA%\layers`, at most 24 GB and at most a tenth of the free disk; `LAYERS_CACHE` names another folder.

## Inside

`main.c` the view and what is fetched first; `stream.c` chunks of the scan; `surf.c` the surface; `gpu.c` and `shaders/` the drawing; `ui.c` the controls; `win.c`, `mac.m`, `posix.c`, `none.c` the systems. After a change to a shader: `sh shaders/build.sh` (needs glslang). `LAYERS_CHECK=1` turns on Vulkan's checks where they are installed.

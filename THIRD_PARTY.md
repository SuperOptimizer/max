# Code, nets and data by others

max itself is MIT (`LICENSE`). Weights and data are not in this repository. What was made with some of them keeps their terms: see the end.

## Code

**ScrollPrize/villa** (https://github.com/ScrollPrize/villa), MIT, copyright (c) 2024 Vesuvius Challenge. C versions of villa's code, revision 78180bea4:
- `src/wsmnet.h`: the winding surface model, after `atlas_surface/model.py`
- `src/wsm4net.h`: the winding surface model v4, after `winding_models/wsm/model.py` (villa f1fe84e); its weights are published without a licence, are not here and no net of ours starts from them
- `tools/uw/uwsync.c`, `tools/uw/umb.inc`: setting tiles against each other, the centre line, after `atlas_surface/infer_volume.py`
- `tools/uw/uwgraph.c`, `tools/uw/uwgraph.h`: the solver of offsets and signs, after `winding_models/_robust_graph_solver.py` and `atlas_surface/tiled_stitch.py`
- `src/spfit.c`: the spiral's map, after `spiral-fitting/{transforms,flow_fields,gap_parameterization,geom_utils}.py`
- `tools/uw/syncref.py`, `tools/bench/spfit.py`, `tools/bench/spfit_ref.py`, `tools/teach/stosrun.py` run villa's own code from a clone beside them, for comparisons
- The rule by which ground grows from a drawn line (`tools/scribble`) is that of villa's `ink_detection/stos`; the code is ours

villa's licence:

    MIT License

    Copyright (c) 2024 Vesuvius Challenge

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

**From our own repositories**, all MIT, copyright (c) 2026 SuperOpt: `src/wsmtrain.c` and `tools/synscroll` (mega), `tools/uw/volcomp.h` (the volcomp codec), the flattening in `tools/uw/uwflat.c` (ufsm).

**The viewer `layers/`** holds copies of our own volcomp.h (volume-compressor) and surface-compressor, MIT, the latter with its licence and commit beside it. `layers/font.h`: the letters of Aileron by Sora Sagano, CC0.

**Methods from papers, our own code:** SLIM, scalable locally injective mappings (Rabinovich, Poranne, Panozzo, Sorkine-Hornung 2017), in `tools/uw/uwflat.c`.

**Run beside max, not contained in it:** Qualzz's AFV fibre tracer (`AVF_SPLINE_GENERATOR`, Apache-2.0), which `tools/bench/fib/setup.sh` fetches; atlas-fiber-2D (MIT), which `tools/bench/fib/flatnet.py` calls. `src/fibre.c` cuts and blends its tiles as fibrs (praveenperera, Apache-2.0) and villa's `lasagna/qualzz_inference.py` do; the code is ours.

## Nets, none of them in here

| net | by | licence | used for |
|---|---|---|---|
| [Winding Surface Model v3](https://huggingface.co/scrollprize/winding_surface_model_v3) | Vesuvius Challenge team | none stated on its page (December 2026) | every unroll, weights unchanged |
| [Reader V3](https://huggingface.co/domenicor046/reader-v3), [Reader V4](https://huggingface.co/domenicor046/reader-v4) | Domenico Russo | MIT | flat ink maps; teachers |
| [Studio](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt) | Priyank Aranke | code MIT, weights and maps **CC BY-NC 4.0** | flat ink maps; teacher |
| [AFV V2](https://huggingface.co/Qualzz20/afv_fiber_9um_v2), atlas-fiber-2D | Qualzz20 | Apache-2.0; MIT | fibres, judges only |
| [gambiarra](https://huggingface.co/scrollprize/ink_paris4_3d_4.8um_gambiarra), [stos](https://huggingface.co/scrollprize/stos) | Vesuvius Challenge team | MIT | 3D ink of PHercParis4; labels |
| [KALAMOS S](https://github.com/AndreasHad04/kalamos) | AndreasHad04, l1t-w1n, Louis De Puyfontaine, Domenico Russo, evilaliv3 | MIT by its card | compared with, never a teacher |

## Data

- **The scans** and the published surfaces: Vesuvius Challenge, https://scrollprize.org/data, CC BY-NC 4.0 and its data terms.
- **ATLAS-30K**: Qualzz20, MIT. **atlas-30k-flips**: Daniel Tommasi, MIT. **vctomo-align**: AndreasHad04, MIT.
- **Centre lines** in `tools/bench/contest/*-umb*.txt`: SharpMeow's vesuvius-center-lines, MIT; each scroll's file of settings says which line and what was changed.
- **Ink labels by hand**: each set, its author and its licence stand in `data/labels.tsv`; the sets behind the published surfaces in `data/set-sources.tsv`. Many are CC BY-NC 4.0.
- **Infrared photographs of the fragments**: EduceLab-Scrolls, copyright EduceLab / University of Kentucky (Parsons et al. 2023, doi 10.48550/arXiv.2304.02084), under that set's own terms.

## What is CC BY-NC 4.0 and not MIT

Every ink map with Studio in it, the mean of the three readers among them; every label volume made from such a map; every net taught with them: **our 3D ink net and our small flat net, weights and maps**. Everything made from the scans keeps the terms of the scans.

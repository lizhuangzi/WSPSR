# Weight-Space Programming for Super-Resolution under Unknown Imaging Degradations

Code, prompts, session outputs and result files of the paper
*Weight-Space Programming for Super-Resolution under Unknown Imaging Degradations*.

A large language model (GPT-6.2 Astra in our experiments) receives a small set of unpaired low-resolution images from
an unknown source and writes one **weight-space program** for a bicubic-trained x4 network (RRDB, PSNR-oriented):

| part | what the LLM writes | file in a session folder |
|---|---|---|
| diagnosis `S` | the source's imaging pipeline as executable code, `degrade(hr) -> lr` | `degrade.py` |
| edit `E` | the code that changes the network's weights, using the diagnosis | `adapt.py` |
| check `C` | its own tests of the diagnosis and of the edited network | `program.md` and the helper scripts |

The loss on clean bicubic input is bounded by a fixed limit (1.0 dB), and because the diagnosis is code, it can be run
and compared with the true pipeline.

## Layout

```
prompts/    what the LLM is given
  TASK.md                      the task text of the main sessions
  TASK_no_forward_program.md   the task text of the ablation without a forward program
  TASK_1_image.md, TASK_10_images.md   the task texts of the sessions with fewer unpaired images
  resolve.py                   the tool file in the session's workspace
  run_gpu.py                   the only way a session can compute (requests go to a relay)
sessions/   what the LLM wrote (66 sessions, index in sessions/index.json)
  main/                26 scored sessions on the ten pipelines of the main table
  no_forward_program/  10 sessions of the ablation
  local_luminance/      6 sessions on three additional pipelines (appendix)
  fewer_images/        24 sessions with 10 or 1 unpaired images on the ten pipelines (appendix);
                       the folder name gives the number of images (n10, n1)
results/    stored result files (per-image PSNR-Y, SSIM-Y, LPIPS, colour-aligned PSNR-Y) and the readings made from them
code/       the scripts that produced them, as they were run
```

## The ten pipelines

`code/sr_main_conds.py` defines them. Every parameter is drawn once from a fixed seed.

| group | pipelines |
|---|---|
| K, a blur kernel only | anisotropic Gaussian, defocus disk, double image |
| H, higher order | blur + JPEG, blur + noise, blur + noise + JPEG |
| O, a colour or tone step after a blur | Adobe RGB read as sRGB, wrong YCbCr matrix, S-curve, white-balance error |

`code/sr_lum_conds.py` holds the additional pipelines of the appendix (demosaicing, lateral chromatic aberration,
vignetting). A fourth pipeline in that file, over-sharpening, is not in the paper; its baseline result files are in
`results/local_luminance`.

## How a session is run

1. A case folder is made with `TASK.md`, `resolve.py`, `run_gpu.py` and the low-resolution images of one pipeline. The
   folder name is a random code; the pipeline's name is not in it.
2. `code/sr_relay.py` runs outside the session's sandbox and passes the session's scripts to the GPU machine.
3. `code/run_session.sh <round> <case>` starts one session (Codex CLI, model `gpt-6.2-astra`, high reasoning effort)
   with the fixed launch text in that script. The session works alone until it hands in its weights.
4. `code/sr_audit_codex.py` lists every command of the stored transcript for the audit; `code/sr_tokens.py` sums the
   token use.
5. Only then are the handed-in weights scored on the test images (`python sr_main.py agents KEY SUB`).

## Scripts and what they produce

| script | content |
|---|---|
| `sr_main.py blind` | unedited network, BSRNet, Real-ESRNet, DCLS (two settings) |
| `sr_cdformer.py` | CDFormer (two settings) |
| `sr_main.py base` | fixed recipe on the true pipeline, self-supervised fine-tuning on the same images, colour map |
| `sr_main.py agents` | the sessions' weights; the fixed recipe and the colour map on each session's diagnosis |
| `sr_main_tab.py`, `sr_cdformer_tab.py` | the reading of the main comparison |
| `sr_dk.py`, `sr_dk_tab.py` | fixed recipe with a kernel estimated by DCLS in place of the diagnosis |
| `sr_eq.py`, `sr_eq_tab.py` | comparison at equal clean cost |
| `sr_srtta.py`, `sr_srtta_tab.py` | SRTTA on the same images |
| `sr_bsrft.py`, `sr_bsrft_tab.py` | BSRNet fine-tuned on the same images |
| `sr_net2.py`, `sr_net2_tab.py` | a session's diagnosis reused on a second network (SwinIR) |
| `sr_an_tab.py` | ablation without a forward program |
| `sr_diag_tab.py` | fidelity of each diagnosis to the true pipeline |
| `sr_ci.py`, `sr_abs_tab.py` | bootstrap intervals; absolute PSNR-Y |
| `sr_lum_score.py`, `sr_lum_tab.py` | the additional pipelines of the appendix |
| `sr_nimg_cases.py`, `sr_nimg_score.py`, `sr_nimg_tab.py` | sessions with 10 or 1 unpaired images (`results/fewer_images`) |
| `sr_shift_eval.py`, `sr_shift_tab.py` | shift-compensated score on the double-image pipeline (`results/fewer_images/shift_ghost.json`) |
| `sr_sens.py`, `sr_sens_tab.py` | fixed recipe with other batch seeds and other clean-cost limits (`results/sensitivity`) |
| `sr_paper_*.py`, `sr_cdf_paper.py` | LaTeX tables written from the stored files |
| `sr_fig*.py` | figures |

The other modules in `code/` are imported by these.

## Data and weights (not included)

Nothing here is redistributed; obtain the files from their authors.

- Images: DIV2K (fitting and validation), BSD100 and Urban100 (the 200 source test images), and BSD100, Urban100,
  Manga109, Set5, Set14 (the 328 clean test images).
- Networks: RRDB PSNR x4 and SwinIR-M classical x4 (loaded with `spandrel`), BSRNet (KAIR), Real-ESRNet x4plus,
  DCLS x4 (settings 1 and 2), CDFormer x4, SRTTA (EDSR and classifier files).

## Notes for reading the code

- The scripts are published as they were run. Paths of the form `/hy-tmp/...` are those of the GPU machine: the store
  for data and weights (also read from the environment variable `IQA_STORE`), `/hy-tmp/dl` for the baseline weights and
  `/hy-tmp/proj/results` for the result files. Change them to your own.
- `<project>` stands for the local project folder.
- In file names and comments, "agent" means one LLM session. Comments that refer to `protocol_log.md` point to the
  laboratory log of the project, which is not part of this release.
- `sessions/` holds the files as the LLM wrote them. They are outputs, not maintained code.
- Packages: see `requirements.txt`.

Third-party code that was ported is listed in `THIRD_PARTY.md`.

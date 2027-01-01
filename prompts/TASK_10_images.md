# Task

A super-resolution network (x4, 16.7M weights, 23 residual-in-residual dense blocks) was trained on low-resolution
images made by bicubic downscaling. It is now used on images from one new source whose imaging pipeline is different
and not known. You have 10 low-resolution images from that source. Their high-resolution versions are not available,
and there are no pairs of any kind from the source.

**Write and run one program that adapts the network's weights to this source.** The program has three parts, and all
three are yours:

1. **A model of the pipeline**: a function `degrade(hr)` that makes, from a high-resolution image, the low-resolution
   image the source would have delivered. You have to work it out from the 10 images: what was done to them, in what
   order, with what parameters. Say which parts you are sure of and which you are not.
2. **The edit of the weights**: what data to make with your model, what to train or write, where in the network, how,
   for how long. Gradients are allowed, and so is everything else that ends in a set of weights: training of all or
   some layers, your own losses and constraints, closed-form solves, values written by hand, or any combination.
3. **Checks**: how you know the model fits the 10 images, that the edited network does on them what it should, and
   that it still works on ordinary input.

The parts depend on each other. A model that is wrong in one part loses most of the possible gain, and a model of a
difference that is not there lowers the quality. If a check after the edit shows that the model was wrong, correct the
model and edit again. How you divide your budget between the parts is yours to decide.

The result is scored on real images from the source, not on images made by your model: a network adapted to a detail
of the model that the real images do not have can lose there while it looks good on model-made images.

## How it is judged

There is a limit and a score.

- **The limit.** The adapted network must stay usable on ordinary bicubic input: its PSNR on the luminance channel on
  bicubic input may fall by **at most 1.0 dB** against the original network, as a mean over several hundred images of many
  kinds (photographs, buildings, drawings) that you do not have. You can measure it on the generic images
  (`R.bicubic(hr)`); a mean over a few images can hang on a single one, so look at the single images too, and leave
  yourself a margin. A result that loses more than 1.2 dB there has broken the limit.
- **The score.** Within the limit: PSNR on the luminance channel against high-resolution images you cannot see, for
  200 other images from the same source put through the same pipeline. The output is compared with the original
  high-resolution image as it is: if the source changed the colours or the tones, the network has to give back the
  original ones. The higher the better.

Your result is compared, under the same limit, with a scripted reference that takes **your** `degrade.py` as it is:
a few short runs of `R.finetune` on all weights with several learning rates, numbers of images and shares of bicubic
pairs, the best of them on held-out model-made images trained for longer (about 2400 s in all). You may hand in
something close to that recipe if you find nothing better, but then say so.

## What you have

- This folder. `run_gpu.py` is the only way to compute: `python -I run_gpu.py myscript.py` uploads a Python script,
  runs it on a GPU machine inside your case folder, waits and prints its output (the last 30,000 characters). Give the
  shell call a timeout of 11 minutes. A script can wait for the GPU while other jobs run; the wait is not booked.
  - One script is stopped after 1500 seconds of running time, and the time is booked. Split long work into several
    scripts and print progress as you go; the output is stored as it is written.
  - If the call returns before the script has ended, or the connection is lost, the script keeps running:
    `python -I run_gpu.py --wait` waits again and prints the output, `python -I run_gpu.py --tail myscript.py` prints
    the stored output so far, `python -I run_gpu.py --status` shows the budget used and whether a script is queued or
    running, `python -I run_gpu.py --kill` stops it. Only one script of yours can be queued or running at a time.
  - `python -I run_gpu.py --get PATH` copies one small file (an image to look at, a text file) from the case folder to this
    folder. Do not copy `submission/edited.pt` here: it is read where it is, and copying it wastes your time.
  - The machine's CPUs are shared and slow: do work on whole images with torch on the GPU.
- The case folder on the GPU machine (the working directory of your scripts): `target_lr/t00.png ... t09.png` (the 10
  low-resolution images from the source), `work/` (your scripts), `submission/`. You can write anywhere inside it.
- `import resolve as R` in your scripts: the network, 50 generic high-resolution images (other scenes than the target
  images), statistics for comparing sets of images, a fine-tuning helper and least-squares primitives. Its source is
  `resolve.py` in this folder; read it. Everything in it is optional.
- GPU budget: 3600 seconds of script running time in total (about 10 s per call go to start-up). Each call prints what
  is used. Everything counts: the analysis of the images, trials, checks, the final training. Plan before you
  compute, keep some of the 50 images out of any fit or training to check your result on them, and keep enough budget
  for the final run and for saving it. Save intermediate weights of long runs, so that a stopped script is not lost.
- Disk space on the GPU machine is short: keep at most about 400 MB in your case folder at any time (one state dict is
  67 MB), and delete files in `work/` that you no longer need.

## Rules

- The deliverable has the architecture of the original network: a state dict with the same keys and shapes. No filter
  in front of the network, no added layer, no second network.
- Use only the original network, the generic images and the 10 target images: no other weights, no other data.
- Work only in this folder and through `run_gpu.py`. All computation on the images goes through `run_gpu.py`: apart
  from `run_gpu.py` itself, do not run Python or other analysis code on this computer. Do not open a shell on the GPU
  machine yourself, do not read other files of this computer or of the GPU machine, do not use the internet.

## Deliverables

1. `submission/edited.pt` in the case folder, written with `R.save(net, "submission/edited.pt")`. Write a first usable
   version early and replace it when you have a better one.
2. `degrade.py` in this folder: your final model of the pipeline, one function `degrade(hr)` that maps a uint8 RGB
   array (H, W, 3), sides multiples of 8, to the uint8 low-resolution array (H/4, W/4, 3). numpy, torch and cv2 only;
   deterministic or with a fixed seed. It must be the model your final weights were made with.
3. `adapt.py` in this folder: the script that produces `submission/edited.pt` from the original network and
   `degrade.py`.
4. `program.md` in this folder: the program as a list of steps a reader could redo.
   - The model: each step of the pipeline you found, the evidence for it, how sure you are, and what you looked for
     and did not find.
   - The edit: the data, what was trained or written, the settings, and the reason for each choice.
   - The checks: what you measured on held-out images, on the 10 target images and on bicubic input, and what you
     changed because of a check.
   - What you tried that did not help.

End with a short summary of what you found and did.

Note: the descriptions inside `resolve.py` speak of 20 target images; in this task `R.targets()` returns the 10 images of `target_lr/`.

# CS 549 Learning for Robotics (Bilkent, Fall 2026): course materials

This repository holds the slides, the kinematics, optimization and motion-planning readings and the interactive demonstrations of CS 549.
Everything else about the course (assignments, announcements, grades) is on Moodle.

## Slides

- `slides/01-intro-and-the-stack.pdf`
- `slides/02-learning-overlay-and-frames.pdf`
- `slides/03-transforms-fk-jacobian.pdf`
- `slides/04-optimization-1.pdf`
- `slides/05-constrained-optimization.pdf`
- `slides/06-motion-planning.pdf`
  <!-- sections:begin -->
- `slides/07-statics-and-grasp-selection.pdf` ([in the browser](https://oz-oguz.github.io/cs549-materials/slides/statics-and-grasp-selection/), [its demonstrations](https://oz-oguz.github.io/cs549-demos/statics-and-grasp-selection/): browser demonstrations and recorded Drake simulations; nothing to install)
- `slides/v2/08-deep-reinforcement-learning-part-a.pdf`
- `slides/v2/08-deep-reinforcement-learning-part-a-support.pdf` · adapted from Sergey Levine, CS 285 (UC Berkeley)
- `slides/v22/09-generative-models/` ([in the browser](https://oz-oguz.github.io/cs549-materials/slides/v22/09-generative-models/), with its interactive demonstrations in `slides/v22/09-generative-models/demos/`; `slides/v22/09-generative-models/demos/pusht/README.md` says how to run the PushT lab live) · adapted from Oier Mees, Robot Learning (ETH Zürich)
- `slides/v22/10-sequence-modeling/` ([in the browser](https://oz-oguz.github.io/cs549-materials/slides/v22/10-sequence-modeling/), with its interactive demonstrations in `slides/v22/10-sequence-modeling/demos/`) · adapted from Oier Mees, Robot Learning (ETH Zürich)
- `slides/v22/11-world-models/` ([in the browser](https://oz-oguz.github.io/cs549-materials/slides/v22/11-world-models/), with interactive demonstrations) · adapted from Oier Mees, Robot Learning (ETH Zürich)
  <!-- sections:end -->

The slides' "run it live" buttons open the demonstrations. A button for a browser module opens that module on
the published site, already set to the slide's example. A button for a Drake demonstration opens the guide in
`demos/`, which says how to install and run it on your own computer.

## The kinematics reading

`reading/kinematics-essentials/` is the reading on kinematic foundations with its companion files.
Open `chapter-01.pdf` from that folder, because its links open files beside it, and read its
`README.html` first if a link does not open. The Drake demonstrations in it are optional enrichment.

## The optimization reading

`reading/optimization-essentials/` is Chapter 2, on optimization and constrained inverse kinematics, with its
companion files. Open `chapter-02-essentials.pdf`, or `chapter-02-essentials.html` in a browser; read the folder's
`README.html` first. The reading's interactive examples need a local web server from a downloaded copy
(`python3 launch.py` in that folder), and they open directly on the published site,
https://oz-oguz.github.io/cs549-materials/reading/optimization-essentials/chapter-02-essentials.html . Its Drake demonstrations are optional.

## The motion-planning reading

`reading/motion-planning-essentials/` is Chapter 3, on motion planning, with its companion files. Open
`chapter-03-essentials.pdf`, or `chapter-03-essentials.html` in a browser; read the folder's `README.html` first.
Its interactive examples need a local web server from a downloaded copy (`python3 launch.py` in that folder), and
they open directly on the published site, https://oz-oguz.github.io/cs549-materials/reading/motion-planning-essentials/chapter-03-essentials.html .

## Interactive modules

Each folder under `modules/` holds one browser demonstration, `index.html`, which explains its controls on screen.
The easiest way to use them is the published site, https://oz-oguz.github.io/cs549-materials/ , where every module and PDF of this
repository opens in the browser (for example https://oz-oguz.github.io/cs549-materials/modules/two-link-arm/ or
https://oz-oguz.github.io/cs549-materials/modules/opt-explorer/). From a downloaded copy, open a module's `index.html` in any current
browser; the rotations module needs WebGL and an internet connection the first time, and the
optimization explorer needs a local web server: run `python3 -m http.server` in this repository's
folder and open `http://localhost:8000/modules/opt-explorer/`.

## Drake demonstrations

`demos/` holds the ten demonstrations that run a seven-joint robot arm in the Drake robotics toolbox, with
`demos/README.md` as their setup guide (also at https://oz-oguz.github.io/cs549-materials/demos/). They run in Python on Linux, on Apple-silicon
Macs and under WSL on Windows, and they are optional: the slides carry their results.

Updated 2026-11-23. © 2026 Özgür S. Öğüz, Bilkent University. Licensed under CC BY 4.0: use and adapt these materials freely, but credit the source as described in `LICENSE.md`. The FR3 robot model inside the reading package keeps its own Apache 2.0 license and notice.

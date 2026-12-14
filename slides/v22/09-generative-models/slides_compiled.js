window.SLIDES_DATA = [
 {
  "sid": "S01",
  "title": "Learning for Robotics",
  "layout": "title",
  "subtitle": "Lecture 9: Generative Models",
  "byline": "Slides adapted from Oier Mees, <em>Robot Learning: From Fundamentals to Foundation Models</em>, ETH Zürich, Spring 2026",
  "notes": "",
  "provenance": {
   "ts_sec": 3
  }
 },
 {
  "sid": "S02",
  "title": "Recap: Why Generative Modeling for Robotics?",
  "bullets": [
   "<strong>Stochasticity:</strong> Many (infinite) ways to close a drawer with a 7-DoF robot arm.",
   "<strong>Expert Inconsistency:</strong> Human operators might use different ways to push a drawer shut, with different arm configurations or speeds."
  ],
  "figure": "fig_f02_drawer.png",
  "fig_size": "med",
  "notes": "",
  "provenance": {
   "ts_sec": 18
  }
 },
 {
  "sid": "S03",
  "title": "Recap: Multimodal Behavior",
  "bullets": [
   "Deterministic MSE behavioral cloning fails due to <strong>“averaging” of modes</strong> (hitting the obstacle instead of going left or right).",
   "<strong>Goal:</strong> Learn the <strong>full distribution</strong> over actions."
  ],
  "figure": "fig_f03_ski_avg.png",
  "fig_size": "med",
  "notes": "",
  "provenance": {
   "ts_sec": 107
  }
 },
 {
  "sid": "S04",
  "title": "Generative Modeling",
  "bullets": [
   "<strong>Goal:</strong> Learn complex, full distributions: $$p_\\theta(x) \\;\\longrightarrow\\; \\text{in robotics } \\pi_\\theta(a_t \\mid s_t)$$"
  ],
  "cards": [
   {
    "head": "How to Encode a Distribution",
    "tag": "VAEs",
    "body": "Learn a compact latent representation."
   },
   {
    "head": "How to Sample from a Distribution",
    "tag": "Diffusion Models",
    "body": "Iteratively denoise Gaussian noise into clean samples."
   },
   {
    "head": "How to Transport through a Distribution",
    "tag": "Flow Models",
    "body": "Learn a deterministic velocity field mapping noise to data."
   }
  ],
  "notes": "",
  "provenance": {
   "ts_sec": 132
  }
 },
 {
  "sid": "S05",
  "title": "Generative Modeling",
  "bullets": [
   "A generative model converts samples from a simple initial distribution $p(z)$ (e.g., standard Gaussian noise) to a complex data distribution $p_{\\text{data}}(x)$."
  ],
  "figure": "fig_f05_noise_cat.png",
  "fig_size": "med",
  "caption": "$z \\sim p(z) \\;\\xrightarrow{\\;\\text{Generative Model}\\;}\\; x \\sim p_{\\text{data}}(x)$",
  "notes": "",
  "provenance": {
   "ts_sec": 185
  }
 },
 {
  "sid": "S06",
  "title": "Latent Variable Models",
  "bullets": [
   "Output is still Gaussian, but receives an additional latent input $z$.",
   "Can represent “any” multimodal distribution — popular example: <strong>conditional VAEs</strong>."
  ],
  "math_box": "$$\\pi(a \\mid o, z) = f_\\theta(o, z) \\qquad \\text{(Conditional Decoder)}$$",
  "figure": "fig_f06_ski_latent.png",
  "fig_size": "sm",
  "caption": "$z_{\\text{left}} \\sim \\mathcal{N}(0, I) \\qquad\\qquad z_{\\text{right}} \\sim \\mathcal{N}(0, I)$",
  "notes": "",
  "provenance": {
   "ts_sec": 239
  }
 },
 {
  "sid": "S07",
  "title": "Autoencoder",
  "bullets": [
   "Compress input $x$ into a compact latent representation $z$, then reconstruct $x'$."
  ],
  "svg": "ae",
  "math_box": "$$z = f_\\phi(x), \\qquad x' = g_\\theta(z), \\qquad \\mathcal{L} = \\underbrace{\\left\\| x - g_\\theta\\!\\big(f_\\phi(x)\\big) \\right\\|^2}_{\\text{Reconstruction}}$$",
  "deck_link": {
   "url": "autoencoders/",
   "label": "autoencoders"
  },
  "notes": "",
  "provenance": {
   "ts_sec": 278
  }
 },
 {
  "sid": "S08",
  "title": "Issues with Autoencoders",
  "bullets": [
   "Latent space has <strong>no structure</strong> — encoder can place clusters anywhere.",
   "Bottleneck size is the <strong>only regularizer</strong>.",
   "$z$ is <strong>deterministic</strong> — we cannot sample new data at test time."
  ],
  "figure": "fig_f08_ae_latent.png",
  "fig_size": "med",
  "notes": "",
  "provenance": {
   "ts_sec": 336
  }
 },
 {
  "sid": "S09",
  "title": "Variational Autoencoders (VAEs)",
  "bullets": [
   "Constrain $z$ to follow a distribution, often $p(z) = \\mathcal{N}(0, I)$.",
   "Forces latent space to be <u>continuous, structured &amp; sampleable</u>."
  ],
  "svg": "vae",
  "math_box": "$$\\log p_\\theta(x) \\ge \\underbrace{-D_{\\mathrm{KL}}\\!\\Big(q_\\phi(z \\mid x) \\,\\big\\|\\, p(z)\\Big)}_{\\substack{\\text{Regularization:}\\\\\\text{are latents } z \\text{ close to prior } p(z)\\text{?}}} \\;+\\; \\underbrace{\\mathbb{E}_{q_\\phi(z \\mid x)}\\!\\big[\\log p_\\theta(x \\mid z)\\big]}_{\\substack{\\text{Reconstruction:}\\\\\\text{how well does } z \\text{ explain } x\\text{?}}}$$",
  "deck_link": {
   "url": "vae/",
   "label": "VAE course"
  },
  "notes": "",
  "provenance": {
   "ts_sec": 402
  }
 },
 {
  "sid": "S10",
  "title": "Reparameterization Trick",
  "bullets": [
   "<strong>Problem:</strong> Stochastic sampling $z \\sim \\mathcal{N}(\\mu, \\sigma^2)$ is non-differentiable."
  ],
  "figure": "fig_f10_reparam.png",
  "fig_size": "tall",
  "notes": "",
  "provenance": {
   "ts_sec": 529
  }
 },
 {
  "sid": "S11",
  "title": "Derivation: REINFORCE vs. Reparameterization",
  "steps": 5,
  "derivation": [
   {
    "step": 0,
    "eq": "$$\\nabla_\\phi \\mathcal{L} = \\nabla_\\phi \\int q_\\phi(z \\mid x)\\, f(z)\\, dz$$",
    "note": ""
   },
   {
    "step": 0,
    "subhead": "Option 1) Score Function Estimator — REINFORCE"
   },
   {
    "step": 0,
    "eq": "$$\\nabla_\\phi \\mathcal{L} = \\mathbb{E}_{z \\sim q_\\phi(z \\mid x)}\\!\\big[f(z)\\, \\nabla_\\phi \\log q_\\phi(z \\mid x)\\big]$$",
    "note": "Uses values of $f$, without $\\nabla_z f$; often high variance"
   },
   {
    "step": 1,
    "subhead": "Option 2) Reparameterization"
   },
   {
    "step": 1,
    "eq": "$$z = \\mu_\\phi(x) + \\sigma_\\phi(x) \\odot \\epsilon, \\quad \\epsilon \\sim \\mathcal{N}(0, I)$$",
    "note": "Reparam. $z \\to \\epsilon$; $p(\\epsilon)$ is independent of $\\phi$"
   },
   {
    "step": 2,
    "eq": "$$\\nabla_\\phi \\mathcal{L} = \\nabla_\\phi \\int p(\\epsilon)\\, f\\big(\\mu_\\phi(x) + \\sigma_\\phi(x) \\odot \\epsilon\\big)\\, d\\epsilon$$",
    "note": "Leibniz / linearity: move $\\nabla_\\phi$ inside integral"
   },
   {
    "step": 3,
    "eq": "$$\\nabla_\\phi \\mathcal{L} = \\mathbb{E}_{\\epsilon \\sim \\mathcal{N}(0, I)}\\!\\Big[\\nabla_\\phi f\\big(\\mu_\\phi(x) + \\sigma_\\phi(x) \\odot \\epsilon\\big)\\Big]$$",
    "note": "Uses $\\nabla_z f$ through the sample path; often lower variance"
   },
   {
    "step": 4,
    "eq": "$$\\nabla_\\phi \\mathcal{L} \\approx \\frac{\\partial f}{\\partial z} \\cdot \\frac{\\partial z}{\\partial \\phi}, \\quad \\text{where } \\frac{\\partial z}{\\partial \\mu_\\phi} = 1, \\;\\; \\frac{\\partial z}{\\partial \\sigma_\\phi} = \\epsilon$$",
    "note": "Chain Rule",
    "highlight": true
   }
  ],
  "aside_note": "<strong>Notation note:</strong> $f(z)$ is the per-sample objective inside $\\mathcal{L} = \\mathbb{E}_{q_\\phi}[f(z)]$ — in a VAE, the decoder reconstruction term $\\log p_\\theta(x \\mid z)$ (so $\\frac{\\partial f}{\\partial z}$ comes from the decoder); in RL, the return.",
  "notes": "",
  "provenance": {
   "ts_sec": 615
  }
 },
 {
  "sid": "S12",
  "title": "Variational Autoencoders (VAEs) — Properties",
  "bullets": [
   "Latent space is <strong>continuous &amp; structured</strong>.",
   "<strong>Generative:</strong> Any $z \\sim p(z)$ decodes meaningfully (no encoder needed at test time).",
   "<strong>Smooth:</strong> Nearby $z$'s produce similar outputs."
  ],
  "figure": "fig_f16_vae_latent.png",
  "fig_size": "med",
  "notes": "",
  "provenance": {
   "ts_sec": 805
  }
 },
 {
  "sid": "S13",
  "title": "Issues with Variational Autoencoders",
  "bullets": [
   "<strong>Posterior Collapse:</strong> A powerful decoder can learn to model $p(x)$ directly while ignoring $z$.",
   "<strong>Prior Mismatch:</strong> Sampling $z \\sim \\mathcal{N}(0, I)$ at test time can land in low-density gaps the decoder was never trained on, hallucinating unsafe actions."
  ],
  "caption_top": "Test time: $z \\sim \\mathcal{N}(0, I) \\to$ lands in $z_{\\text{left}}$ (✓), $z_{\\text{right}}$ (✓), or gap (✗)",
  "figure": "fig_f17_prior_mis.png",
  "fig_size": "sm",
  "caption": "Training time: $z_{\\text{left}} \\sim q_\\phi(z \\mid x_{\\text{left}}) = \\mathcal{N}(\\mu_{\\text{left}}, \\sigma_{\\text{left}}^2), \\quad z_{\\text{right}} \\sim q_\\phi(z \\mid x_{\\text{right}}) = \\mathcal{N}(\\mu_{\\text{right}}, \\sigma_{\\text{right}}^2)$",
  "notes": "",
  "provenance": {
   "ts_sec": 847
  }
 },
 {
  "sid": "S14",
  "title": "Vector Quantized VAE (VQ-VAE)",
  "bullets": [
   "Replace the continuous Gaussian latent $z$ with a <strong>discrete codebook</strong> of $K$ learned vectors.",
   "Force the encoder to <strong>“commit”</strong> to a discrete code via nearest-neighbor lookup."
  ],
  "figure": "fig_f18_vqvae_arch.png",
  "fig_size": "med",
  "citation": "Neural Discrete Representation Learning — van den Oord, Vinyals et al. (2017)",
  "notes": "",
  "provenance": {
   "ts_sec": 945
  }
 },
 {
  "sid": "S15",
  "title": "VQ-VAE: Straight-Through Estimator (STE)",
  "bullets": [
   "What is the nearest codebook vector $\\mathcal{C} = \\{e_1, e_2, \\dots, e_K\\}$? $$z_q(x) = e_k \\qquad \\text{where} \\quad k = \\underbrace{\\arg\\min_j \\|z_e(x) - e_j\\|_2}_{\\text{Not differentiable! (piecewise constant)}}$$"
  ],
  "callout": "<strong>Straight-Through Estimator (STE):</strong> copy gradients from decoder input ($z_q$) directly to encoder output ($z_e$), bypassing $\\arg\\min$: $$\\frac{\\partial z_q}{\\partial z_e} \\approx I \\;\\Longrightarrow\\; \\nabla_{z_e}\\mathcal{L} \\approx \\nabla_{z_q}\\mathcal{L}$$ $$z_q = z_e + \\mathrm{sg}\\big[z_q - z_e\\big] \\qquad \\Longrightarrow \\qquad \\frac{\\partial z_q}{\\partial z_e} = \\frac{\\partial z_e}{\\partial z_e} + \\frac{\\partial\\,\\mathrm{sg}[z_q - z_e]}{\\partial z_e} = 1 + 0 = 1$$",
  "notes": "",
  "provenance": {
   "ts_sec": 1019
  }
 },
 {
  "sid": "S16",
  "title": "VQ-VAE: Training",
  "math_box": "$$\\mathcal{L} = \\underbrace{\\big\\|x - D(z_q)\\big\\|_2^2}_{\\text{Reconstruction}} \\;+\\; \\underbrace{\\big\\|\\mathrm{sg}(z_e) - e_k\\big\\|_2^2}_{\\text{Codebook}} \\;+\\; \\underbrace{\\beta\\big\\|z_e - \\mathrm{sg}(e_k)\\big\\|_2^2}_{\\text{Commitment}}$$",
  "cards": [
   {
    "head": "Reconstruction",
    "body": "Did the decoder recover $x$ from the quantized code? Trains encoder &amp; decoder jointly via STE."
   },
   {
    "head": "Codebook",
    "body": "Moves codebook vectors $e_k$ toward encoder outputs $z_e$ to learn a representative vocabulary."
   },
   {
    "head": "Commitment",
    "body": "Forces encoder $z_e$ to stay close to its chosen $e_k$, preventing unbounded latent growth."
   }
  ],
  "bridge": "Training gives us the codebook $\\mathcal{C}$ and decoder $D$, <strong>but how do we sample new data at test time?</strong>",
  "notes": "",
  "provenance": {
   "ts_sec": 1142
  }
 },
 {
  "sid": "S17",
  "title": "VQ-VAE: How to Generate New Data?",
  "numbered": [
   "<strong>Training Stage:</strong> $x \\xrightarrow{\\text{encoder}} z_e \\xrightarrow{\\arg\\min} e_k \\in \\mathcal{C} = \\{e_1, e_2, \\dots, e_K\\}$",
   "<strong>Collect code indices per training sample:</strong> $\\mathcal{D} = \\{k^{(1)}, k^{(2)}, \\dots, k^{(N)}\\}$",
   "<strong>Learn a categorical prior over code sequences</strong> (e.g., autoregressive transformer): $$p(k_1, \\dots, k_n) = \\prod_{i=1}^{n} p(k_i \\mid k_1, \\dots, k_{i-1})$$",
   "<strong>Inference time:</strong><br>(I) Sample index $k_i \\sim p(k_i \\mid k_1, \\dots, k_{i-1})$;<br>(II) Lookup $e_{k_i} = \\mathrm{Lookup}(\\mathcal{C}, k_i)$;<br>(III) Decode $\\hat{x} = D(e_{k_1}, \\dots, e_{k_n})$."
  ],
  "notes": "",
  "provenance": {
   "ts_sec": 1226
  }
 },
 {
  "sid": "S18",
  "title": "Autoencoder vs. VAE vs. VQ-VAE",
  "figure": "fig_f22_3way_lat.png",
  "fig_size": "med",
  "pros": [
   "Fixes posterior collapse",
   "No prior mismatch",
   "Discrete, controllable, good compression"
  ],
  "cons": [
   "Codebook collapse $\\longrightarrow$ Finite Scalar Quantization (FSQ)",
   "Need to determine $K$ in advance",
   "Reconstruction still uses MSE — mean-seeking outputs remain"
  ],
  "notes": "",
  "provenance": {
   "ts_sec": 1296
  }
 },
 {
  "sid": "S19",
  "title": "Applications of VQ-VAEs in Robot Learning",
  "figure": "fig_f23_vq_apps.png",
  "fig_size": "full",
  "notes": "",
  "provenance": {
   "ts_sec": 1372
  },
  "clips": [
   "s19_gaia1.mp4",
   "s19_cosmos.mp4",
   "s19_genie.mp4"
  ]
 },
 {
  "sid": "S20",
  "title": "Diffusion",
  "bullets": [
   "VQ-VAEs still have mean-seeking outputs due to MSE.",
   "<strong>Diffusion</strong> learns complex distributions over continuous variables without latent bottlenecks."
  ],
  "figure": "fig_f24_diff_cats.png",
  "fig_size": "med",
  "notes": "",
  "provenance": {
   "ts_sec": 1447
  }
 },
 {
  "sid": "S21",
  "deck_link": {
   "url": "https://docs.google.com/presentation/d/1__qAAN9HF31sZPYkRfy3AA2Wuh0Vho8-haRFFUXpmPo/edit",
   "label": "DDPM in depth (Google Slides)"
  },
  "demo_link": {
   "href": "demos/diffusion_lab_9.html#forward",
   "label": "Open demo: forward noising"
  },
  "title": "Diffusion: Forward Process",
  "bullets": [
   "Iteratively add Gaussian noise according to noise schedule $\\beta_i$:"
  ],
  "math_box": "$$x_{i+1} = \\underbrace{\\sqrt{1 - \\beta_{i+1}}}_\\text{Signal Decay}\\, x_i \\;+\\; \\underbrace{\\sqrt{\\beta_{i+1}}}_\\text{Noise Scale}\\, \\epsilon_i, \\qquad \\epsilon_i \\sim \\mathcal{N}(0, I) \\quad \\text{(Reparameterization Trick)}$$",
  "figure": "fig_f25_fwd_cats.png",
  "fig_size": "med",
  "notes": "",
  "provenance": {
   "ts_sec": 1544
  }
 },
 {
  "sid": "S22",
  "title": "Diffusion: Backward Process",
  "bullets": [
   "True reverse $p(x_{i-1} \\mid x_i)$ is <strong>intractable</strong> (infinite clean images could have produced the noisy version).",
   "<strong>Solution:</strong> Predict the accumulated noise and construct the reverse mean with the correct scaling: $$\\mu_\\theta(x_i,i)=\\frac{x_i}{\\sqrt{\\alpha_i}}-\\frac{1-\\alpha_i}{\\sqrt{\\alpha_i}\\sqrt{1-\\bar\\alpha_i}}\\,\\epsilon_\\theta(x_i,i)$$"
  ],
  "figure": "fig_f26_bwd_cats.png",
  "fig_size": "med",
  "notes": "",
  "provenance": {
   "ts_sec": 1616
  }
 },
 {
  "sid": "S23",
  "title": "Diffusion: Objective",
  "bullets": [
   "Same ELBO as VAE, extended across $T$ denoising steps with fixed forward process $q$:"
  ],
  "math_box": "$$\\begin{aligned}\\log p_\\theta(x_0)\\ge{}&-\\underbrace{D_{\\mathrm{KL}}(q(x_T\\mid x_0)\\|p(x_T))}_{\\text{Prior}}\\\\&-\\sum_{i=2}^T\\underbrace{\\mathbb E_{q(x_i\\mid x_0)}\\!\\left[D_{\\mathrm{KL}}(q(x_{i-1}\\mid x_i,x_0)\\|p_\\theta(x_{i-1}\\mid x_i))\\right]}_{\\text{Denoising}}\\\\&+\\underbrace{\\mathbb E_{q(x_1\\mid x_0)}[\\log p_\\theta(x_0\\mid x_1)]}_{\\text{Reconstruction}}\\end{aligned}$$",
  "callout": "KL between two Gaussians has closed form. For fixed reverse variance, the denoising term is a weighted noise error (plus a constant independent of $\\theta$): $$\\lambda_i\\,\\mathbb E_{\\bar\\epsilon}\\|\\bar\\epsilon-\\epsilon_\\theta(x_i,i)\\|^2,\\qquad \\lambda_i=\\frac{\\beta_i^2}{2\\sigma_i^2\\alpha_i(1-\\bar\\alpha_i)}\\quad (i>1).$$ <strong>Drop the weights</strong> to train with $$\\mathcal L_{\\mathrm{simple}}=\\mathbb E_{i,x_0,\\bar\\epsilon}\\!\\left[\\|\\bar\\epsilon-\\epsilon_\\theta(x_i,i)\\|^2\\right],\\quad \\bar\\epsilon\\sim\\mathcal N(0,I).$$",
  "citation": "Denoising Diffusion Probabilistic Models — Ho et al. (2020)",
  "notes": "",
  "provenance": {
   "ts_sec": 1712
  }
 },
 {
  "sid": "S24",
  "demo_link": {
   "href": "demos/diffusion_lab_9.html?lab.i=250&lab.p=18#forward",
   "label": "Open demo: direct vs iterative"
  },
  "title": "Diffusion: Efficient Training (“Teleportation”)",
  "steps": 7,
  "row_gap": 2.4,
  "compact": true,
  "math_box": "$$\\mathcal L_{\\mathrm{simple}}=\\mathbb E_{i\\sim\\mathcal U(1,T),\\;x_0,\\;\\bar\\epsilon\\sim\\mathcal N(0,I)}\\!\\left[\\|\\bar\\epsilon-\\epsilon_\\theta(x_i,i)\\|^2\\right]$$",
  "caption_top": "Requires “teleporting” to $x_i$ instead of the iterative forward process, $\\mathcal{O}(T)$",
  "derivation": [
   {
    "step": 1,
    "label": "Forward process",
    "eq": "$$x_{i+1} = \\sqrt{1 - \\beta_{i+1}}\\,x_i + \\sqrt{\\beta_{i+1}}\\,\\epsilon_i, \\qquad \\epsilon_i \\sim \\mathcal{N}(0, I)$$",
    "right": "$$\\alpha_i = 1 - \\beta_i$$<small>Signal retention, for algebraic convenience</small>"
   },
   {
    "step": 2,
    "label": "Expand",
    "eq": "$$x_1 = \\sqrt{\\alpha_1}\\,x_0 + \\sqrt{1-\\alpha_1}\\,\\epsilon_0, \\qquad x_2 = \\sqrt{\\alpha_2}\\,x_1 + \\sqrt{1-\\alpha_2}\\,\\epsilon_1$$"
   },
   {
    "step": 3,
    "label": "Substitute",
    "eq": "$$\\begin{aligned} x_2 &= \\sqrt{\\alpha_2}\\big(\\sqrt{\\alpha_1}\\,x_0 + \\sqrt{1-\\alpha_1}\\,\\epsilon_0\\big) + \\sqrt{1-\\alpha_2}\\,\\epsilon_1 \\\\ &= \\sqrt{\\alpha_1\\alpha_2}\\,x_0 + \\sqrt{\\alpha_2(1-\\alpha_1)}\\,\\epsilon_0 + \\sqrt{1-\\alpha_2}\\,\\epsilon_1 \\end{aligned}$$",
    "right": "$$\\alpha_2(1-\\alpha_1) + (1-\\alpha_2) = 1 - \\alpha_1\\alpha_2$$<small>Variance of the two independent noise terms</small>"
   },
   {
    "step": 4,
    "label": "Gaussian sum",
    "eq": "$$\\mathcal{N}(0, \\sigma_a^2 I) + \\mathcal{N}(0, \\sigma_b^2 I) = \\mathcal{N}\\big(0, (\\sigma_a^2+\\sigma_b^2)I\\big)$$",
    "right": "$$\\Rightarrow\\; x_2 = \\sqrt{\\alpha_1\\alpha_2}\\,x_0 + \\sqrt{1-\\alpha_1\\alpha_2}\\,\\bar{\\epsilon}$$"
   },
   {
    "step": 5,
    "label": "Generalizing",
    "eq": "$$\\text{Signal coefficient} = \\sqrt{\\alpha_i\\alpha_{i-1}\\cdots\\alpha_1} = \\sqrt{\\textstyle\\prod_{j=1}^{i}\\alpha_j} = \\sqrt{\\bar{\\alpha}_i}$$",
    "right": "$$\\boxed{\\,x_i = \\sqrt{\\bar{\\alpha}_i}\\,x_0 + \\sqrt{1 - \\bar{\\alpha}_i}\\,\\bar{\\epsilon}\\,}$$",
    "highlight": true
   }
  ],
  "takeaway_step": 6,
  "takeaway": "Allows “teleporting” from $x_0$ to any noisy $x_i$ in a single step, $\\mathcal{O}(1)$!",
  "notes": "",
  "provenance": {
   "ts_sec": 1824
  }
 },
 {
  "sid": "S25",
  "title": "Diffusion: DDPM Sampling",
  "algorithm": {
   "title": "<strong>Algorithm</strong> DDPM sampling",
   "lines": [
    {
     "code": "$x_T \\sim \\mathcal{N}(0, I)$",
     "comment": "start from pure noise"
    },
    {
     "code": "<strong>for</strong> $i = T, \\dots, 1$ <strong>do</strong>",
     "comment": "$T = 1000$ for images: very slow"
    },
    {
     "indent": 1,
     "code": "$z \\sim \\mathcal{N}(0, I)$ <strong>if</strong> $i > 1$, <strong>else</strong> $z = 0$",
     "comment": "no noise on the last step"
    },
    {
     "indent": 1,
     "code": "$\\displaystyle x_{i-1} = \\underbrace{\\frac{1}{\\sqrt{\\alpha_i}}\\!\\left(x_i - \\frac{1 - \\alpha_i}{\\sqrt{1 - \\bar{\\alpha}_i}}\\,\\epsilon_\\theta(x_i, i)\\right)}_{\\text{predicted mean}} + \\underbrace{\\sigma_i z}_{\\text{Langevin noise}}$",
     "comment": "typically $\\sigma_i = \\sqrt{\\beta_i}$"
    },
    {
     "code": "<strong>end for</strong>"
    },
    {
     "code": "<strong>return</strong> $x_0$"
    }
   ]
  },
  "callout": [
   "Adding $\\sigma_i z$ preserves sample diversity and prevents collapse toward the mean.",
   "<strong>SDE view:</strong> DDPM is a discretized Stochastic Differential Equation.",
   "Each step = a score step along $\\nabla_{x_i}\\log p_i(x_i) \\approx -\\epsilon_\\theta(x_i, i)/\\sqrt{1-\\bar\\alpha_i}$, plus Langevin noise."
  ],
  "notes": "",
  "provenance": {
   "ts_sec": 1936
  }
 },
 {
  "sid": "S26",
  "deck_link": {
   "url": "https://docs.google.com/presentation/d/1-3OvAyUwigyBLzAgzu9Lb88oZ9pdFJBd2xDZmbA4X1k/edit",
   "label": "DDIM in depth (Google Slides)"
  },
  "demo_link": {
   "href": "demos/diffusion_lab_9.html#samplers",
   "label": "Open demo: DDPM vs DDIM"
  },
  "title": "Diffusion: DDIM Sampling",
  "algorithm": {
   "title": "<strong>Algorithm</strong> DDIM sampling",
   "require": "timestep subsequence $\\tau=\\{t_1\\lt\\cdots\\lt t_K=T\\}$, $t_0=0$; write $x_i,\\bar\\alpha_i$ for $x_{t_i},\\bar\\alpha_{t_i}$",
   "lines": [
    {
     "code": "$x_K \\sim \\mathcal{N}(0, I)$",
     "comment": "$x_K = x_{t_K} = x_T$"
    },
    {
     "code": "<strong>for</strong> $i = K, K-1, \\dots, 1$ <strong>do</strong>",
     "comment": "e.g. $K = 20$ sampling steps"
    },
    {
     "indent": 1,
     "code": "$\\displaystyle \\hat{x}_0 = \\frac{x_i - \\sqrt{1 - \\bar{\\alpha}_i}\\,\\epsilon_\\theta(x_i, t_i)}{\\sqrt{\\bar{\\alpha}_i}}$",
     "comment": "(I) estimate clean sample: inverse teleportation"
    },
    {
     "indent": 1,
     "code": "$x_{i-1} = \\sqrt{\\bar{\\alpha}_{i-1}}\\,\\hat{x}_0 + \\sqrt{1 - \\bar{\\alpha}_{i-1}}\\,\\epsilon_\\theta(x_i, t_i)$",
     "comment": "(II) re-noise deterministically: <strong>no noise term!</strong>"
    },
    {
     "code": "<strong>end for</strong>"
    },
    {
     "code": "<strong>return</strong> $x_0$",
     "comment": "$\\bar\\alpha_{t_0} = 1$"
    }
   ]
  },
  "callout": [
   "$\\bar\\alpha_{i-1}$ comes from the preceding entry of $\\tau$, <strong>not necessarily the previous training timestep</strong>.",
   "This enables skipping timesteps: $K \\ll T$ network evaluations.",
   "DDIM is Song et al.’s generalized sampler with $\\eta = 0$."
  ],
  "citation": "Denoising Diffusion Implicit Models — Song et al. (2020)",
  "notes": "",
  "provenance": {
   "ts_sec": 2061
  }
 },
 {
  "sid": "S27",
  "title": "Conditional Generation",
  "bridge": "Everything covered so far is <u>unconditional generation</u> from noise ($p(x)$). What about <strong>conditional generation</strong>?",
  "figure": "fig_f31_cond_astro.png",
  "fig_size": "med",
  "caption": "Pass conditioning $c$ (prompt or robot task/observation) into the noise predictor: $\\epsilon_\\theta(x_t, t, c)$",
  "notes": "",
  "provenance": {
   "ts_sec": 2154
  }
 },
 {
  "sid": "S28",
  "demo_link": {
   "href": "demos/diffusion_lab_9.html#guidance",
   "label": "Open demo: guidance"
  },
  "title": "Classifier-Free Guidance (CFG)",
  "bullets": [
   "<strong>Problems:</strong> Model may ignore conditioning; classifier guidance required training a separate noisy classifier $p(c \\mid x_t)$.",
   "<strong>Solution:</strong> Train a single model for conditional &amp; unconditional generation by randomly dropping $c \\to \\emptyset$ during training."
  ],
  "math_box": "$$\\hat{\\epsilon} = \\underbrace{\\epsilon_\\theta(x_t, t, \\emptyset)}_{\\text{Unconditional}} \\;+\\; \\underbrace{w}_{\\substack{\\text{Guidance Scale}\\\\\\text{fidelity vs. diversity}}} \\underbrace{\\Big(\\epsilon_\\theta(x_t, t, c) - \\epsilon_\\theta(x_t, t, \\emptyset)\\Big)}_{\\text{Guidance} = \\text{Conditional} - \\text{Unconditional}}$$",
  "citation": "Classifier-Free Diffusion Guidance — Ho & Salimans (2022)",
  "notes": "",
  "provenance": {
   "ts_sec": 2202
  },
  "callout": "Convention here: $w=0$ is unconditional, $w=1$ is conditional, and $w>1$ strengthens guidance. This $w=1+w_{\\text{Ho--Salimans}}$."
 },
 {
  "sid": "S29",
  "demo_link": {
   "href": "demos/pusht/pusht_lab_9.html?pusht.mode=replay#generate",
   "label": "Open demo: Diffusion Policy"
  },
  "title": "Case Study: Diffusion Policy",
  "bullets": [
   "Predict a sequence of <strong>robot actions</strong> $A_t$ from observations $O_t$.",
   "<strong>DDPM training.</strong> Estimate the noise in a noisy action sequence. $$\\hat\\epsilon = \\epsilon_\\theta(O_t,A_t^k,k),\\quad \\mathcal L = \\mathrm{MSE}(\\epsilon,\\hat\\epsilon)$$",
   "<strong>DDIM in the demo.</strong> Step from $k$ to $s\\lt k$ using the current noise estimate. $$A_t^s = \\sqrt{\\bar\\alpha_s}\\,\\hat A_t^0 + \\sqrt{1-\\bar\\alpha_s}\\,\\hat\\epsilon$$"
  ],
  "figure": "fig_f33_dp_pusht.png",
  "figure_video": {
   "file": "highlight_pusht_process.mp4",
   "label": "Push-T · Colored points converge into a sequence of robot actions before each push."
  },
  "citation": "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion — Chi et al. (2023)",
  "notes": "",
  "provenance": {
   "ts_sec": 2330
  }
 },
 {
  "sid": "S30",
  "title": "Case Study: Diffusion Policy Architecture",
  "bullets": [
   "Observation embedding $O_t$ computed <strong>once</strong> before $K$ denoising steps.",
   "1D temporal U-Net conditioned via <strong>Feature-wise Linear Modulation (FiLM)</strong>, or Transformer cross-attention.",
   "Handles multimodality in human demonstrations."
  ],
  "figure": "fig_f34_dp_arch.png",
  "fig_size": "med",
  "citation": "Diffusion Policy — Chi et al. (2023)",
  "notes": "",
  "provenance": {
   "ts_sec": 2418
  }
 },
 {
  "sid": "S31",
  "title": "What’s Missing?",
  "steps": 2,
  "figure": "fig_f35_dp_demos.png",
  "clips": [
   "highlight_pusht_process.mp4",
   "highlight_sauce.mp4"
  ],
  "citation": "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion — Chi et al. (2023)",
  "fig_size": "tall",
  "overlay_bullets": [
   "Specialist Models",
   "Single Task Policies",
   "Not Scalable",
   "Sensitive to Hyperparams"
  ],
  "notes": "",
  "provenance": {
   "ts_sec": 2478
  }
 },
 {
  "sid": "S32",
  "title": "Scaling Diffusion in Robotics: Octo",
  "bullets": [
   "Generalist Transformer model trained on <strong>800k trajectories</strong>.",
   "<strong>Readout tokens</strong> compress observations and task context; conditional diffusion decoding head attends to readout tokens.",
   "Conditioned on natural language instructions or goal images."
  ],
  "figure": "fig_f37_octo.png",
  "fig_size": "med",
  "citation": "Octo: An Open-Source Generalist Robot Policy — Ghosh*, Walke*, Pertsch*, Black*, Mees* et al. (RSS, 2024)",
  "notes": "",
  "provenance": {
   "ts_sec": 2522
  }
 },
 {
  "sid": "S33",
  "title": "Scaling Diffusion in Robotics: DiT Block Policy",
  "bullets": [
   "Replaces cross-attention with <strong>Adaptive Layer-Norm (AdaLN-Zero)</strong>.",
   "Scales stably with model &amp; data size to long-horizon bimanual dexterous tasks (1500+ timesteps, e.g., sushi cutting)."
  ],
  "figure": "fig_f38_dit.png",
  "clips": [
   "s33_sushi.mp4"
  ],
  "fig_size": "med",
  "citation": "The Ingredients for Robotic Diffusion Transformers — Dasari, Mees et al. (ICRA, 2025)",
  "notes": "",
  "provenance": {
   "ts_sec": 2575
  }
 },
 {
  "sid": "S34",
  "demo_link": {
   "href": "demos/diffusion_lab_9.html#flow",
   "label": "Open demo: flow matching"
  },
  "title": "Flow Matching",
  "bullets": [
   "Learn a velocity field $v_\\theta(x_t, t)$ transporting noise $\\epsilon \\sim \\mathcal{N}(0, I)$ to data $x_0 \\sim p(x_0)$ along continuous paths: $$x_t = \\underbrace{(1 - t)\\epsilon + t\\,x_0}_{\\text{Straight conditional interpolant}}, \\qquad \\epsilon \\sim \\mathcal{N}(0, I), \\quad t \\in [0, 1]$$",
   "<strong>Training:</strong> $$\\mathcal{L} = \\mathbb{E}_{t, x_0, \\epsilon}\\!\\Big[\\big\\|\\underbrace{v_\\theta(x_t, t)}_{\\text{Predicted velocity}} - \\underbrace{(x_0 - \\epsilon)}_{\\text{Conditional target velocity}}\\big\\|^2\\Big]$$",
   "<strong>Inference (Euler ODE):</strong> $\\; x_{t + \\Delta t} = x_t + v_\\theta(x_t, t)\\,\\Delta t$"
  ],
  "callout": "For this linear interpolant, noise and velocity predictions can be converted: $$v_\\theta(x_t,t)=\\frac{x_t-\\epsilon_\\theta(x_t,t)}{t}\\quad(t>0),\\qquad \\mathcal L_v(t)=\\frac{1}{t^2}\\mathcal L_\\epsilon(t).$$ <strong>Time convention:</strong> flow puts data at $t=1$; diffusion puts data at index $0$.",
  "citation": "Flow Matching for Generative Modeling — Lipman et al. (2023)",
  "notes": "",
  "provenance": {
   "ts_sec": 2626
  }
 },
 {
  "sid": "S35",
  "demo_link": {
   "href": "demos/diffusion_lab_9.html?lab.view=reflow&lab.k=1#flow",
   "label": "Open demo: rectified flow"
  },
  "title": "Rectified Flow",
  "bullets": [
   "Retrains Flow Matching on noise–data pairs coupled by its own flow, <strong>straightening transport paths</strong> for faster, fewer-step integration. Crossings in the illustration belong to training pairing lines, not exact trajectories of a well-posed ODE."
  ],
  "figure": "fig_f40_rectflow.png",
  "fig_size": "tall",
  "citation": "Visualization: Alec Helbling · Rectified Flow (Liu et al., 2022)",
  "notes": "",
  "provenance": {
   "ts_sec": 2788
  }
 },
 {
  "sid": "S36",
  "demo_link": {
   "href": "demos/pusht/pusht_lab_9.html?pusht.mode=replay#compare",
   "label": "Open demo: Diffusion vs flow on PushT"
  },
  "title": "Case Study: $\\pi_0$",
  "bullets": [
   "Fine-tunes a VLM (SigLIP + Gemma + 300M action expert) to produce robot actions via <strong>Flow Matching</strong>.",
   "Samples flow-time $\\tau$ from a <strong>shifted Beta distribution</strong> to focus training on noisier (harder action-prediction) steps."
  ],
  "figure": "fig_f41_pi0.png",
  "fig_size": "med",
  "citation": "$\\pi_0$: A Vision-Language-Action Flow Model for General Robot Control — Physical Intelligence (2024)",
  "notes": "",
  "provenance": {
   "ts_sec": 2886
  }
 },
 {
  "sid": "S37",
  "demo_link": {
   "href": "demos/diffusion_lab_9.html?lab.view=ddim#flow",
   "label": "Backup: DDIM = Euler"
  },
  "title": "Conclusion",
  "cards": [
   {
    "head": "Latent Variable Models",
    "body": "<strong>AE:</strong> Compressed representation via reconstruction.<br/><strong>VAE:</strong> Constrain latent to prior via reparameterization.<br/><strong>VQ-VAE:</strong> Discretize latent space with learned codebook."
   },
   {
    "head": "Diffusion Models",
    "body": "<strong>DDPM:</strong> Iteratively denoise Gaussian noise.<br/><strong>DDIM:</strong> Faster deterministic non-Markovian sampling.<br/><strong>CFG:</strong> Blend conditional &amp; unconditional scores."
   },
   {
    "head": "Flow Models",
    "body": "<strong>Flow Matching:</strong> Velocity field transporting noise to data.<br/><strong>Rectified Flow:</strong> Straighten ODE paths via iterative reflow."
   }
  ],
  "unify": true,
  "notes": "",
  "provenance": {
   "ts_sec": 2940
  },
  "callout": "DDIM is the $\\eta=0$ member of Song et al.’s generalized sampler, <strong>not DDPM with its random term deleted</strong>. Compare flow and diffusion after matching paths and reversing the time convention (flow data at $t=1$; diffusion data at index $0$)."
 },
 {
  "sid": "S38",
  "title": "References & Provenance",
  "refs": [
   "<strong>Source Lecture:</strong> Oier Mees, <em>Robot Learning 2026 – Lecture 6: Generative Models</em>, ETH Zürich (23.03.2026). <a href=\"https://www.youtube.com/watch?v=qd6Ldsuu46I\" target=\"_blank\" rel=\"noopener\">YouTube</a> · <a href=\"https://cvg.ethz.ch/lectures/Robot-Learning/\" target=\"_blank\" rel=\"noopener\">Course Page</a> · <a href=\"https://github.com/mees-robot-learning-course/ethz-course-2026\" target=\"_blank\" rel=\"noopener\">Course Repo</a>",
   "<strong>VQ-VAE:</strong> van den Oord, Vinyals &amp; Kavukcuoglu (2017), <em>Neural Discrete Representation Learning</em>.",
   "<strong>Tokenization &amp; Robot VQ-VAE:</strong> Hu et al. (2023) <em>GAIA-1</em>; Agarwal et al. (2025) <em>Cosmos</em>; Ye et al. (2024) <em>LAPA</em>; Bruce et al. (2024) <em>Genie</em>; Mees et al. (2022); Lee et al. (2024) <em>VQ-BeT</em>.",
   "<strong>Diffusion &amp; Guidance:</strong> Ho et al. (2020) <em>DDPM</em>; Song et al. (2020) <em>DDIM</em>; Ho &amp; Salimans (2022) <em>Classifier-Free Diffusion Guidance</em>.",
   "<strong>Robotics Diffusion:</strong> Chi et al. (2023) <em>Diffusion Policy</em>; Ghosh et al. (RSS 2024) <em>Octo</em>; Dasari, Mees et al. (ICRA 2025) <em>DiT Block Policy</em>.",
   "<strong>Flow Matching &amp; VLA:</strong> Lipman et al. (2023) <em>Flow Matching for Generative Modeling</em>; Liu et al. (2022) <em>Rectified Flow</em> (visual by Alec Helbling); Physical Intelligence (2024) <em>$\\pi_0$</em>."
  ],
  "notes": "",
  "provenance": {
   "ts_sec": 3056
  }
 }
];

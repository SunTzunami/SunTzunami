<h3>Hi, thanks for visiting.</h3>

Please check this for more detailed info about me/my projects **[suntzunami.github.io](https://suntzunami.github.io/)**.

---

<h3>Current Interests</h3>

- **Causal Inference:** separating genuine mechanisms from confounders in complex systems (how do we know what is *actually* driving a result?).
- **Small Language Models:** architectures that run locally on everyday consumer hardware (normal 4–8 GB RAM PCs, not RTX 5070s :) ). Studying tool-calling, agent routing, and inference efficiency under strict constraints.
- **Systematic Evaluation & Governance:** assessing conceptual soundness, failure modes, and fairness across multi-objective trade-offs (accuracy, latency, cost) in high-stakes decision systems.

**Hobbies:** Coding, 日本語の勉強 (JLPT N3; working toward N2), Reading, Football / Futsal, Cooking (for family & friends), Running ([4,600+ km tracked since Jan 2024](https://www.strava.com/athletes/34661664))

---

<h3>Technical Skills</h3>

- **Languages:** Python • R • C/C++ • SQL
- **Tools & Data:** Git • Docker • Azure DevOps • FastAPI • PostgreSQL • Milvus • Azure Blob Storage
- **Certifications:** GARP Risk and AI Certificate (Oct 2026) • CFA Program Level I (Mar 2026)
- **Spoken:** English • Hindi • Japanese (JLPT N3, CEFR B1)

---

<h3>Publications</h3>

1. **[SpendSight: Privacy-Preserving Personal Finance Q&A with Sub-2B LLMs](https://github.com/SunTzunami/SpendSight-benchmark)** *(first author)*
   *FinNLP Workshop @ EMNLP 2026 · HAIPS Workshop @ COLM 2026*
   Benchmarked six sub-2B local LLMs on a 115-query personal finance suite across single-agent and dual-agent (tool selection + parameter generation) setups on an 8 GB M1 Mac. One of the best setups reached **89.1% task accuracy in ~3s using 1.2 GB RAM**.

2. **[Robustness of Cultural Norm Reasoning Under Language and Context Perturbations](https://github.com/Cohere-Labs-Community/Cultural-Context-Robustness)** *(second author)*
   *Culture × AI Workshop @ ICML 2026 · StereACuLT Workshop @ ACL 2026*
   Tested whether LLMs genuinely reason over cultural context or rely on surface cues by perturbing prompt language and context across models on the NormAd benchmark; helped build the evaluation and analysis pipelines.

3. **MultiCulturalRiddle: A Multicultural Benchmark of Riddles** *(co-author)*
   *Multilingual Representation Learning (MRL) Workshop @ EMNLP 2026*
   Contributed English riddles and human-annotated model outputs to a multicultural benchmark.

4. **[Socioeconomic status and health disparities drive differences in accelerometer-derived physical activity in fatty liver disease and significant fibrosis](https://doi.org/10.1371/journal.pone.0301774)** *(second author)*
   *PLOS ONE, 2024*
   Survey-weighted multivariable logistic regression modeling on accelerometer-derived physical activity data from NHANES (2,648 participants), highlighting both the protective effect of physical activity and socioeconomic/racial disparities in NAFLD prevalence.

5. **[Investigating Innovized Progress Operators with Different Machine Learning Methods](https://link.springer.com/chapter/10.1007/978-3-031-27250-9_10)** *(second author)*
   *Evolutionary Multi-Criterion Optimization (EMO), 2023 · Springer LNCS 13970*
   Compared eight ML methods inside reference-vector-based NSGA-III with innovized operators IP2 and IP3, analyzing hypervolume and run-time trade-offs across benchmark problems.

---

<h3>Selected Works<br><i>(click on the figures to view source code or project pages)</i></h3>

<h4>Anything Arcade (2026)</h4>
Built for the Gemini 3 Tokyo Hackathon: a game where you can upload photos and turn them into playable retro arcade characters in real time (one doesn't see Shohei Ohtani and CR7 in the same image often).
<br><br>
<a href="https://github.com/henrihal/DeepMindHackathon"><img src="https://suntzunami.github.io/images/projects/gemini_hackathon.png" alt="Anything Arcade in-game screenshot" width="600"></a>

<hr>

<h4>FURY-GL Projects (Nov 2020 – Oct 2021)</h4>
<a href="https://fury.gl/latest/index.html">FURY</a> is a Python library for scientific visualization. I contributed to FURY and participated in Google Summer of Code 2021 with it.
<br><br>
<table>
   <tr>
      <th colspan="2" align="center">Misc. animations</th>
   </tr>
   <tr>
      <td><a href="https://github.com/SunTzunami/FURY_experimental/blob/master/animated_surfs_viz.py"><img src="https://raw.githubusercontent.com/SunTzunami/FURY_experimental/master/gifs/animated_surfaces.gif" alt="Animated surfaces visualization" width="300" height="300"></a></td>
      <td><a href="https://github.com/SunTzunami/FURY_experimental/blob/master/brownian_motion_viz.py"><img src="https://raw.githubusercontent.com/SunTzunami/FURY_experimental/master/gifs/brownian.gif" alt="Brownian motion simulation" width="300" height="300"></a></td>
   </tr>
   <tr>
      <th colspan="2" align="center"><a href="https://summerofcode.withgoogle.com/projects/#5165464856035328">Google Summer of Code 2021</a></th>
   </tr>
   <tr>
      <td colspan="2" align="center"><a href="https://github.com/SunTzunami/FURY_experimental/blob/master/molecular_viz_grid.py"><img src="https://raw.githubusercontent.com/SunTzunami/FURY_experimental/master/images/grid_1crn.png" alt="Molecular visualization grid" width="600" height="225"></a></td>
   </tr>
   <tr>
      <td colspan="2">
         I brought molecular visualization tools to FURY with a Python module supporting four representations: <strong>Stick</strong>, <strong>Ribbon</strong>, <strong>Ball and Stick</strong>, and <strong>Sphere</strong>.<br><br>
         <a href="https://github.com/fury-gl/fury/pull/452">Source code (PR #452)</a> · <a href="https://gist.github.com/SunTzunami/a46467157483b798342016b1f77903ae">Final report</a> · <a href="https://blogs.python-gsoc.org/en/suntzunamis-blog/">GSoC Python blog</a>
      </td>
   </tr>
</table>

<hr>

<h4>Is exercising good for one's heart? (Aug 2020 – Dec 2020)</h4>
My first self-experiment tracking resting heart rate against cumulative running (N=1, statistically naive in retrospect, but the project that sparked my interest in applied data science). <a href="https://suntzunami.github.io/projects.html#heart-rate">Full write-up</a> · <a href="mailto:sajagswami@gmail.com">email me</a>.
<br><br>
<img src="https://raw.githubusercontent.com/SunTzunami/SunTzunami/main/misc./rhr.png" alt="Resting heart rate vs cumulative exercise" height="360" width="480">

<hr>

<h4>Transience Animation (Sep 2020)</h4>
A pixel-art animation of Uchiha Itachi built with the <a href="https://github.com/pythonarcade/arcade">Python Arcade framework</a>, with all sprites and backgrounds drawn from scratch in Piskel. <a href="https://api.arcade.academy/en/stable/community/games/sample_games.html#transcience-animation">Featured by Python Arcade</a>.
<br><br>
<a href="https://github.com/SunTzunami/Transience_animation_PyArcade"><img src="https://raw.githubusercontent.com/SunTzunami/Transience_animation_PyArcade/master/Demo/preview.gif" alt="Transience pixel animation preview" height="360" width="480"></a>

<hr>

<h4>Space and Light: High School CS Project (Oct 2018 – Feb 2019)</h4>
I used to hate Turbo C++ until this project let me use my knowledge of math into animations. First time programming felt magical for me personally (and not boring). (<a href="https://suntzunami.github.io/projects.html#space-light">Story</a>)
<br><br>
<table>
   <tr>
      <td><a href="https://github.com/SunTzunami/Space_and_Light"><img src="https://raw.githubusercontent.com/SunTzunami/Space_and_Light/master/Demo/dispersion.gif" alt="Light dispersion simulation" width="260"></a></td>
      <td><a href="https://github.com/SunTzunami/Space_and_Light"><img src="https://raw.githubusercontent.com/SunTzunami/Space_and_Light/master/Demo/sunlight.gif" alt="Sunlight simulation" width="260"></a></td>
      <td><a href="https://github.com/SunTzunami/Space_and_Light"><img src="https://raw.githubusercontent.com/SunTzunami/Space_and_Light/master/Demo/redgiant.gif" alt="Red giant simulation" width="260"></a></td>
   </tr>
</table>

<details>
<summary><b>Archive: Early Finance Projects (2020 – 2021)</b></summary>
<br>
Got interested in finance courtesy <i>The Big Short</i>.
<ol>
   <li><strong>Pairs Trading (Sep 2020 – Jan 2021):</strong> Group project with Finance Club IIT Roorkee implementing pairs trading algorithms from scientific papers. Built an MSE criterion to select pairs and visualized returns.<br><a href="https://github.com/SunTzunami/Pairs_Trading"><img src="https://raw.githubusercontent.com/SunTzunami/SunTzunami/main/misc./mse.png" alt="Pairs trading MSE analysis" height="322" width="390"></a></li><br>
   <li><strong>S&amp;P 500 Backtest (Jul 2020):</strong> An attempt at outperforming the S&amp;P 500 between 1980–2020.<br><a href="https://github.com/SunTzunami/Algorithmic_Trading"><img src="https://raw.githubusercontent.com/SunTzunami/SunTzunami/main/misc./algo1.png" alt="Algorithm vs S&P 500 returns" height="322" width="390"></a></li><br>
   <li><strong>Intraday Strategy (Jul 2020):</strong> Used RSI and ADX indicators for profit booking and position management.<br><a href="https://github.com/SunTzunami/Algorithmic_Trading_Intraday"><img src="https://raw.githubusercontent.com/SunTzunami/SunTzunami/main/misc./intraday_algo.png" alt="Intraday RSI plot" height="147" width="808"></a></li>
</ol>
</details>

---

<h3>Lab Log</h3>

Small questions I've ended up collecting data about (full write-ups on [suntzunami.github.io/lab_log.html](https://suntzunami.github.io/lab_log.html)):

- **[Round Numbers](https://suntzunami.github.io/lab_log.html#round-numbers)** *(2024)*: Can writing `18:07` instead of `18:10` on a gym whiteboard buy you 3 free minutes? *(Spoiler: median buffer went from 0 to 3 min; Cass Sunstein liked the post.)*
- **[Leg Days](https://suntzunami.github.io/lab_log.html#leg-day)** *(2024)*: Do leg days suck? Quantitative heart-rate proof.
- **[Zetamac Scores](https://suntzunami.github.io/lab_log.html#zetamac)** *(2023–2026)*: 140+ logged mental arithmetic attempts tracking speed over time.
- **[Cumulative Exercise](https://suntzunami.github.io/lab_log.html#cumulative-exercise)** *(2024)*: Turning longitudinal running data into video storytelling.
- **[Football Pitch](https://suntzunami.github.io/lab_log.html#football-pitch)** *(2022–2023)*: Final-semester timelapse (and an illustrated poem) of the IIT Roorkee football pitch.

---

<h2>Personal</h2>
<h3>Muses</h3>
Legends who have inspired me and whose work ethic I try to emulate.
<br><br>
<table>
  <tr>
    <td align="center">
      <a href="https://en.wikipedia.org/wiki/Kobe_Bryant"><img src="https://raw.githubusercontent.com/SunTzunami/SunTzunami/main/muses/kb.jpg" alt="Kobe Bryant" width="200" height="200"></a>
      <br><sub><b>Kobe Bryant</b><br><i>"Everything negative - pressure, challenges - is all an opportunity for me to rise."</i></sub>
    </td>
    <td align="center">
      <a href="https://en.wikipedia.org/wiki/Maryam_Mirzakhani"><img src="https://raw.githubusercontent.com/SunTzunami/SunTzunami/main/muses/mm.jpg" alt="Maryam Mirzakhani" width="200" height="200"></a>
      <br><sub><b>Maryam Mirzakhani</b><br><i>"The beauty of mathematics only shows itself to more patient followers."</i></sub>
    </td>
    <td align="center">
      <a href="https://en.wikipedia.org/wiki/Michael_Jordan"><img src="https://raw.githubusercontent.com/SunTzunami/SunTzunami/main/muses/mj.jpg" alt="Michael Jordan" width="200" height="200"></a>
      <br><sub><b>Michael Jordan</b><br><i>"Limits, like fears, are often just an illusion."</i></sub>
    </td>
  </tr>
</table>

<hr>

<h3>Socials</h3>
<p>
  <a href="https://suntzunami.github.io/" target="_blank"><img alt="Website" src="https://img.shields.io/badge/website-suntzunami.github.io-111111?style=for-the-badge" /></a>
  <a href="https://scholar.google.com/citations?user=qtOp1XsAAAAJ&hl=en" target="_blank"><img alt="Google Scholar" src="https://img.shields.io/badge/Google_Scholar-%234285F4?style=for-the-badge&logo=googlescholar&logoColor=white" /></a>
  <a href="https://www.linkedin.com/in/s824s/" target="_blank"><img alt="LinkedIn" src="https://img.shields.io/badge/linkedin-%230077B5.svg?&style=for-the-badge&logo=linkedin&logoColor=white" /></a>
  <a href="https://twitter.com/Swami824" target="_blank"><img alt="X" src="https://img.shields.io/badge/X-%23000000.svg?&style=for-the-badge&logo=x&logoColor=white" /></a>
  <a href="https://medium.com/@sajagswami" target="_blank"><img alt="Medium" src="https://img.shields.io/badge/medium-%2312100E.svg?&style=for-the-badge&logo=medium&logoColor=white" /></a>
  <a href="mailto:sajagswami@gmail.com"><img alt="Email" src="https://img.shields.io/badge/Email-sajagswami%40gmail.com-D14836?style=for-the-badge&logo=gmail&logoColor=white" /></a>
</p>

<br>
<p align="right">
  <br> <blockquote align="right">
   <a href="https://youtu.be/BaTd_F2yIrU?t=787">
   <img src="https://raw.githubusercontent.com/SunTzunami/SunTzunami/main/demo/mamba.gif" alt="Kobe Bryant spinning gif" width="150" height="150"></a> <br>The most important thing is to try and inspire people<br> so that they can be great at whatever they want to do.</blockquote>
  <p align="right">Kobe Bryant</p>
</p>

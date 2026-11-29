"""Reply, action, location and excerpt markers for every comment (formal, impersonal style)."""

OLD_NUM = {k: i + 1 for i, k in enumerate(
    "computers13040097 TII Ghosh ali2023security AHAKONYE2023100676 s24010155 enemosah2024scada LoveAccess JCN Kim "
    "Zhai electronics14163333 Kouloumpris electronics11152464 ma2024dynamic Xiaodong Zunino zhu2023proactive gupta2025 "
    "systems13080659 Wang sanders2023distributed Huang jayanetti2024 electronics13071246 Zhang Larsen Xue "
    "stouffer2023guide Schachinger s25030728 Meng ZHENG2026103697 Tuli sain2026 karami2026securing Kyriakakis HOTESCU "
    "LiRED GNN li2026energyaware karypis1998fast deb2002fast".split())}


def build(ex, table, point, resolve, CN, RN):
    def n(k):
        return f"[{CN[k]}]" if k in CN else "removed"

    def o(k):
        return f"[{OLD_NUM[k]}]"

    out = []
    A = out.append
    A(r"""
\title{Corrections based on the Reviewers' Comments about the Paper: \\
A Dynamic Workload Distribution Algorithm Based on Software-Defined SCADA Systems\\ (Manuscript ID: IoT-67251-2026)}
\author{}
\date{}
\begin{document}
\maketitle
\newpage
\section*{To the Associate Editor and Reviewers}
\justifying{The authors thank the Associate Editor and the two reviewers for their careful reading and for comments that exposed substantive problems in the submitted manuscript. Every comment is addressed below. Each comment is quoted in italics and numbered by reviewer (AE.$k$ for the Associate Editor, R1.$k$ for Reviewer~1, R2.$k$ for Reviewer~2, with R2.M$k$ and R2.m$k$ for its major and minor issues). It is followed by the reply, the action taken, the location of the change in the revised manuscript, and the revised passage in \textcolor{blue}{blue}, copied from the manuscript. All changes are marked in blue in the revised manuscript. Page numbers refer to the revised manuscript.}

\justifying{\emph{Regenerated results.} All experimental results have been regenerated with a corrected simulator that applies identical physics and common random numbers to every scheduler (Section~IV-A), and all values of the submitted version are withdrawn. The new results are mixed and are reported as such. DWDA attains the lowest deadline miss ratio of eight schedulers in the nominal scenario, but it does not improve energy, mean latency or throughput. Several of its stages do not contribute measurably, and a learned DQN baseline is better in three of four workload scenarios. Table~\ref{tab:delta} lists the submitted headline values next to their revised counterparts.}

\justifying{\emph{Corrected errors.} The off-topic Sections~IV-M--IV-Q have been removed. The inconsistency between Algorithm~1 and Eq.~(10) has been resolved by a defined aggregation, Eq.~(12). The sign of the PID error in Eqs.~(13)--(14) has been corrected. The energy accounting has been made consistent ($E=\bar{P}\,T$). The ``Time@500'' values, which had not been simulated, have been removed. The contradictory P99 and DMR values of Tables~III and~IX have been replaced by a single experiment. Fifteen citation and bibliography problems, including the swapped references~[21] and~[22], have been corrected. The keywords, the second author's surname, the byline and the journal header have been fixed.}

\justifying{\emph{Withdrawn claims.} The following claims have been withdrawn: ``the first unified scheduling framework''; ``hard real-time'', ``deterministic'' and ``standards-compliant, deployable'' operation; the 36--81.5\,\% latency improvement; the 0.65\,\% deadline miss ratio; the 10--48\,\% energy savings; the maximum sustainable throughput; the $O(N^{1.09})$ scaling with 365~$\mu$s decisions at 500 nodes; the RL improvements of Table~IX; the attribution of the largest effects to partitioning and prediction; and first rank in every scenario.}

\justifying{\emph{Added.} The revision adds a SCADA-specific system model (Section~III-B) and the implementation details of every stage (Sections~III-D--III-I). It adds a methodology with fairness rules, paired statistics and a learned DQN baseline (Section~IV-A), an ablation of each stage, a stateless-loop sensitivity and a dwell-time sensitivity (Sections~IV-C and IV-D), a validation of NSGA-II against exact Pareto fronts (Section~IV-E), a PID step-load test (Section~IV-F), PPO training inside the simulator (Section~IV-G), direct simulation at five scales with separate entity counts (Section~IV-H), and a limitations section (Section~IV-J).}

\begin{table}[H]
\centering
\caption{Summary of major differences between the submitted and the revised manuscript.}
\label{edited}
\scalebox{.85}{
\begin{tabular}{l|c|c}
\hline\hline
Paper Changes & Submitted Manuscript & Revised Manuscript\T\B\\ \hline\hline
Number of Pages & 15 & 15 \T\B\\\hline
Number of Figures & 12 (36 panels) & 8 (15 panels) \T\B\\\hline
Number of Tables & 15 & 10 \T\B\\\hline
Number of Equations & 23 & 18 \T\B\\\hline
Number of Algorithms & 1 & 1 \T\B\\\hline
Number of References & 43 & 55 \T\B\\\hline
\hline
\end{tabular}}
\end{table}

\begin{table}[H]
\centering
\caption{Headline values of the submitted manuscript and their revised counterparts (nominal Mixed CPS scenario, $n=16$, 30 paired seeds unless noted). The two columns come from different simulators and are not a before/after comparison of the same model.}
\label{tab:delta}
\scalebox{.70}{
\begin{tabular}{lll}
\toprule
\textbf{Quantity} & \textbf{Submitted (withdrawn)} & \textbf{Revised} \\
\midrule
Mean / P99 latency, DWDA & 351.1 / 745.2~$\mu$s & 433.2 / 1331~$\mu$s (Table~IV) \\
Latency improvement over baselines & 36--81.5\,\% & mean: 4.6\,\% \emph{higher} than DQN; P99 equal to DQN \\
Deadline miss ratio, DWDA & 0.65\,\% & 6.46\,\% (lowest of eight schedulers) \\
DMR at $2\times$ load & 15.21\,\% & 7.31\,\% (Fig.~3) \\
Energy & 10--48\,\% savings; 1.05~mJ/task; 13.59~kJ & 8\,\% \emph{more} than every baseline; 195.2~W, 11.71~kJ over 60~s \\
Throughput & 161.7 tasks/s max.\ sustainable & equal to offered load (174.0 tasks/s) for all schedulers \\
P99 of DWDA vs.\ DWDA-RL & 745.2 (Table III) vs.\ 450 / 520~$\mu$s (Table IX) & 1331 vs.\ 1327~$\mu$s, not significant \\
Scaling & $O(N^{1.09})$, 365.4~$\mu$s at 500 nodes (not simulated) & exponent 1.01; 2.15~s per period at 500 nodes (measured) \\
Ablation & partitioning and LSTM most important & hysteresis and feedback loop; S1--S5 no DMR benefit \\
Cross-scenario rank & 1.0 in all scenarios & 2.25 (DQN: 1.5) \\
\bottomrule
\end{tabular}}
\end{table}
\newpage
\section*{To the Associate Editor}
""")

    # ---------------------------------------------------------------- AE
    A(point("AE.1", "AE.1",
        r"""The criticism is accepted. The seven components are established methods, and the revised manuscript says so explicitly rather than presenting them as algorithmic novelty. The contribution has been restated as three items: a placement model that captures what is specific to SCADA (stateful control loops whose relocation costs a state transfer, SIL-dependent safety zones, TSN traffic classes and firm deadlines); a two-timescale architecture with a migration rule that prices state transfer; and an evaluation that attributes the observed effect to individual stages. The evaluation now also tests the SCADA-specific claim directly. With stateful loops, DWDA has the lowest deadline miss ratio. When the same tasks are treated as stateless, EDF Global and the DQN dispatcher miss fewer deadlines than DWDA (Section~IV-D). The benefit of DWDA is therefore tied to the SCADA property that it models, and that limitation is stated.""",
        r"""The contribution list of Section~I has been rewritten to separate adopted techniques from the contribution and to report the mixed findings. Section~II-E has been rewritten to position the work without a novelty claim for the components. Section~III-B (SCADA-specific system model) has been added, and Section~IV-D now includes the stateless-loop sensitivity. The revised contribution statement is reproduced below.""",
        r"Section~I, contribution list (p.~2); Section~II-E (p.~3); Section~III-B (p.~3); Section~IV-D, last paragraph (p.~10).",
        ex(r"The individual techniques are established:", r"does not improve on the knee point.")))

    A(point("AE.2", "AE.2",
        r"""All three problems have been corrected. (i)~\emph{Off-topic content:} Sections~IV-M--IV-Q (uncertainty-based triage, intrusion-detection metrics on SWaT, WADI and ToN-IoT, and operator staffing) are unrelated to workload distribution and have been removed entirely (details under R1.2). (ii)~\emph{Configurations:} the revised manuscript defines exactly one proposed scheme, DWDA with knee-point selection. DWDA-RL differs from it only in Stage~5, and the ablations replace one stage each. All configurations and baselines are evaluated in one experiment on the same 30 seeds and appear in the same tables (details under R2.M1). (iii)~\emph{Inconsistent results:} every result has been regenerated with a corrected simulator, and every number in Tables~IV--X is generated by a script from per-seed result files. Table~\ref{tab:delta} of this letter lists the withdrawn values.""",
        r"""Sections~IV-M--IV-Q, old Eqs.~(18)--(23) and old Tables~XII--XV have been deleted. Section~IV-A now defines the configurations and states the methodology, and Sections~IV-B--IV-J report the regenerated results. The definition of the configurations is reproduced below.""",
        r"Section~IV-A, paragraph ``Configurations'' (p.~8); Section~III-I (p.~7); Tables~IV--V (p.~9).",
        ex(r"\emph{Configurations.} \textbf{DWDA}", r"on the same seeds as the baselines.")))

    A(point("AE.3", "AE.3",
        r"""The implementation details and validations have been added, and the stronger claims have been withdrawn. \emph{Details:} Sections~III-D--III-I now give every parameter of the LSTM, the partitioner, NSGA-II, the selection rule, the migration rule, the PID controller and the PPO agent, including training data, seeds and hyperparameters. \emph{Validation:} NSGA-II has been compared with exact Pareto fronts obtained by enumeration on 40 recorded sub-problems (Section~IV-E). The PID loop has been tested with a step load and five controller variants (Section~IV-F). PPO has been trained inside the simulator, and its outcome is reported (Section~IV-G). These validations produced negative findings that are stated in the manuscript: the knee point selects solutions with a 28\,\% worse worst-case latency ratio than the front contains, the integral and derivative terms of the PID do not help, and the PPO agent does not improve on the knee point. \emph{Claims:} ``hard real-time'', ``deterministic'', ``deployable foundation'' and ``standards-compliant'' have been withdrawn. The timing requirement is now defined as firm real-time, and Section~IV-J states the limitations.""",
        r"""Sections~IV-E, IV-F and IV-G with Tables~VII--VIII and Figs.~5--7 have been added. Section~IV-J (Discussion and Limitations) has been added. The excerpts below give the NSGA-II validation result and the limitations.""",
        r"Sections~III-D--III-I (pp.~4--7); Section~IV-E (pp.~10--11); Section~IV-F (p.~11); Section~IV-G (pp.~11--12); Section~IV-J (pp.~12--13).",
        ex(r"Table~\ref{tab:nsga} and Fig.~\ref{fig:nsga} show that the default setting", r"limits its accuracy.")
        + ex(r"\emph{Firm, not hard, real time.}", r"which was not shown.")))

    A(point("AE.4", "AE.4",
        r"""The irrelevant sections have been removed (R1.2 and R1.7). All results have been regenerated, and every number in the text has been checked against the per-seed result files. All references have been checked against the publisher records: two citations were swapped, nine were attached to statements that the cited work does not support, three entries could not be confirmed and were removed, and one entry listed its first author twice (R1.6). The revised manuscript is submitted for a new review, as recommended.""",
        r"""Section~IV has been rewritten, the reference list has been corrected, and a reproducibility statement has been added to Section~IV-A. The opening of the revised Section~IV is reproduced below.""",
        r"Section~IV, opening paragraph (p.~8); Section~IV-A, paragraph ``Reproducibility'' (p.~9); reference list.",
        ex(r"This section evaluates DWDA in a discrete-event simulator.", r"the values of the submitted version are withdrawn.")))

    # ---------------------------------------------------------------- R1
    A(r"\newpage" + "\n" + r"\section*{To Reviewer \#1}" + "\n" + r"\justifying{The authors thank Reviewer~\#1 for a critical and precise review, which identified the unrelated sections, the citation errors and the inconsistency between Algorithm~1 and Eq.~(10).}" + "\n")
    A(point("R1.0", "R1.0 (summary)",
        r"""The authors thank the reviewer and accept the criticism. The manuscript no longer presents the integration of mature methods as algorithmic innovation, and the unrelated sections and incorrect citations have been removed or corrected. Every result has been regenerated and checked. The individual concerns are answered in R1.1--R1.8.""",
        r"""Section~II-E has been rewritten to state that the components are adopted and to define the contribution as the SCADA-specific combination and its attributable evaluation. The revised positioning is reproduced below.""",
        r"Section~II-E (p.~3).",
        ex(r"DWDA does not introduce a new optimizer, predictor or controller:", r"first unified framework of this kind.")))

    A(point("R1.1", "R1.1",
        r"""The submitted Algorithm~1 and Eq.~(10) described two different rules, and the aggregation of $C_{\mathrm{mig}}(t)$ into \textsc{MigrationCost}$(\Delta S)$ was not defined. They are now one rule that acts at two levels. Eq.~(10) is a per-class admission test (relative improvement above $\eta=15$\,\%, cooldown expired). The admitted classes are ordered by net benefit, and their costs $C_{\mathrm{mig}}(t)$ of Eq.~(11) are summed until the period budget $\theta_{\mathrm{mig}}=1$ or the cap $M_{\max}=5$ is reached (new Eq.~(12)). A class whose incumbent node has become infeasible bypasses the threshold but still counts against the budget. The simulator implements exactly this rule, and the ablation shows its effect: without it, migrations rise from 15 to 1092 per minute and the deadline miss ratio from 6.46\,\% to 8.54\,\%.""",
        r"""Stage~6 of Algorithm~1 has been rewritten as a per-class loop that applies Eq.~(10) and the budget of Eq.~(12). Eq.~(10) is now expressed through $\Delta C(t)$. Eq.~(11) includes the fixed set-up and propagation terms, and Eq.~(12) has been added. The paragraph that defines the aggregation is reproduced below.""",
        r"Section~III-C, Algorithm~1, Stage~6 (p.~5); Section~III-F, Eqs.~(10)--(12) (p.~6); Section~IV-D, Table~VI (p.~10).",
        ex(r"\revised{Equations~(\ref{eq:hysteresis}) and~(\ref{eq:mig_cost}) act at two levels", r"to the tasks that arrive during it.}")))

    A(point("R1.2", "R1.2",
        r"""The reviewer is right: Sections~IV-M--IV-Q have no connection to the problem, the pipeline, the system model or the experiments of this paper. They treat the sensitivity of an uncertainty threshold for routing intrusion-detection events to manual review, the resulting operator workload, a binormal ROC sweep and staffing guidance, using CNN and LSTM detectors on SWaT, WADI and ToN-IoT. They have no significance for DWDA and were included in error.""",
        r"""Sections~IV-M (Sensitivity Analysis of the Uncertainty Threshold Tau), IV-N (Workload and Response Time as Functions of Tau), IV-O (Baseline Operating Point), IV-P (Sensitivity Sweep) and IV-Q (Operational Interpretation and Tuning Guidance) have been deleted, together with old Eqs.~(18)--(23) and old Tables~XII--XV. No revised passage exists because the material was removed.""",
        r"Submitted manuscript, Sections~IV-M--IV-Q (pp.~12--13); deleted, with no counterpart in the revised manuscript."))

    A(point("R1.3", "R1.3",
        r"""In the submitted version the specificity was asserted but not shown. The revision makes it explicit in the model and tests it. The model has four SCADA-specific elements. (i)~Control loops are stateful (24, 12 and 32~KB of loop state for Control, Actuate and Process): executing a task away from its loop's state requires a state fetch, so DWDA places task classes and prices migration. (ii)~Classes with SIL~$\geq3$ are confined to their zone, mirroring IEC~62443 zoning. (iii)~TSN traffic classes follow the SIL. (iv)~Deadlines are end-to-end and firm. Generic edge schedulers treat tasks as independent and stateless. The stateless sensitivity run shows that this distinction decides the outcome: when state fetches are disabled, EDF Global (5.41\,\%) and DQN (5.91\,\%) miss fewer deadlines than DWDA (6.37\,\%); with stateful loops DWDA has the lowest deadline miss ratio. For stateless edge workloads, DWDA has no advantage, and the manuscript says so.""",
        r"""Section~III-B (SCADA-Specific System Model) has been added. Section~II-B now states that the cited edge schedulers treat tasks as stateless, and Section~IV-D reports the stateless sensitivity run. The SCADA constraints are reproduced below.""",
        r"Section~III-B, paragraphs ``Task classes'' and ``SCADA constraints'' (p.~3); Section~II-B, last sentence (p.~2); Section~IV-D, last paragraph (p.~10).",
        ex(r"\emph{SCADA constraints.} Three properties", r"independently of the scheduler.")
        + ex(r"Stateful control loops are the SCADA-specific factor", r"are designed for.")))

    A(point("R1.4", "R1.4",
        r"""The reviewer is correct, and the revised results make the point stronger: the deadline miss ratio of DWDA is 6.46\,\% at nominal load and 7.31\,\% at twice the load, far from what hard real-time control requires. ``Hard real-time'' has been replaced by firm real-time, defined as in~"""
        + resolve(r"\cite{buttazzo2011hard}")
        + r""": a late result has no value, misses are measured rather than excluded, and no schedulability guarantee is given. ``Deterministic'' performance claims have been withdrawn for the same reason.""",
        r"""The definition has been added to Section~III-B, and the terminology has been revised in the abstract, the Introduction, Section~III, the index terms (``firm real-time scheduling'') and Section~IV-J. The definition is reproduced below.""",
        r"Abstract; Index Terms; Section~I (p.~1); Section~III-B, paragraph ``Timing requirement'' (p.~3); Section~IV-J (p.~13).",
        ex(r"\emph{Timing requirement.} A deadline miss", r"remain on dedicated PLCs.")))

    A(point("R1.5", "R1.5",
        r"""Neither value is retained. The P99 latencies of the submitted Tables~III (745.2~$\mu$s) and~IX (450 and 520~$\mu$s) are inconsistent and cannot be reconciled, so both tables have been withdrawn. In the revision, DWDA, DWDA-RL and all baselines are evaluated in one experiment on the same 30 seeds and the same workload, and Table~IV contains the final results. The P99 latency is 1331~$\mu$s for DWDA and 1327~$\mu$s for DWDA-RL, a difference that is not statistically significant ($p=0.36$).""",
        r"""The submitted Tables~III--V and~IX have been replaced by Tables~IV (all metrics, all configurations) and~V (paired statistics). Section~IV-G reports the DWDA-RL result. Table~IV is reproduced below.""",
        r"Section~IV-B, Tables~IV and~V (p.~9); Section~IV-G (pp.~11--12).",
        table(r"\caption{\color{blue}Nominal performance (Mixed CPS")))

    rows = [
        ("Wang", "NSGA-II with Q-learning, cited for METIS-style multilevel partitioning (swapped with [22])", "cited for NSGA-II variants (Section II-C)"),
        ("sanders2023distributed", "multilevel graph partitioning, cited for NSGA-II convergence (swapped with [21])", "cited for multilevel partitioning (Section II-C)"),
        ("systems13080659", "NSGA-II with deep RL for manufacturing, cited for communication locality", "cited for RL-driven NSGA-II (Section II-C)"),
        ("Huang", "edge-oriented partitioning of dynamic graphs, cited for RL with evolutionary optimization", "cited for locality-oriented partitioning (Section II-C)"),
        ("TII", "IDS for IoT-SCADA traffic, cited for limitations of SCADA architectures", "cited for traffic classification and intrusion detection (Section I)"),
        ("LoveAccess", "encrypted SCADA traffic classification, cited for static workload distribution", "cited for traffic classification (Section I)"),
        ("JCN", "encoded SCADA traffic classification, cited for static workload distribution", "cited for traffic classification (Section I)"),
        ("Xue", "SD-TSN scheduling, cited for PSO-based security-aware scheduling", "cited for deterministic SD-TSN transport (Sections I, II-A)"),
        ("ZHENG2026103697", "TSN guard-band compression and preemption, cited for PSO-based security-aware scheduling", "cited for TSN frame preemption (Section II-A)"),
        ("Tuli", "AI-augmented workflow scheduling, cited for limitations of orchestration in safety-critical OT", "described as an AI-augmented edge-cloud scheduler (Section II-D)"),
        ("Zhai", "industrial cloud-edge offloading, cited for reactive autoscaling", "cited for industrial cloud-edge offloading (Sections I, II-B)"),
        ("stouffer2023guide", "first author listed twice", "author list and report number corrected"),
        ("Xiaodong", "record (title, venue) could not be confirmed", "removed; SD-TSN statements cite [Zunino], [Guo], [Xue]"),
        ("Schachinger", "record could not be confirmed", "removed; the IEC 62443-2-1:2024 standard is cited directly"),
        ("GNN", "page field copied from another entry; record could not be confirmed", "removed"),
    ]
    tab = "\n".join(
        f"{{{o(k)}}} & {n(k) if n(k) != 'removed' else '--'} & {desc} & {act} \\\\" for k, desc, act in rows)
    tab = tab.replace("[Zunino]", n("Zunino")).replace("[Guo]", n("electronics13071246")).replace("[Xue]", n("Xue"))
    A(point("R1.6", "R1.6",
        r"""Both citations were wrong; the two references were swapped. Reference~[21] (Wang et al., an improved NSGA-II with Q-learning for workflow scheduling) was cited for METIS-style multilevel partitioning, and reference~[22] (Sanders and Seemaier, distributed deep multilevel graph partitioning) for NSGA-II. Prompted by this comment, every reference was checked against its publisher or arXiv record. Table~\ref{tab:refs} of this letter lists all problems found and their corrections. Three entries whose bibliographic records could not be confirmed have been removed rather than kept unverified, and 15 references required by the revision have been added (PPO, DQN, LSTM, knee points, hypervolume, firm real-time, queueing, fairness index, DVFS, the ondemand governor, IEEE~802.1Qbv, IEC~61508, IEC~62443-2-1, Kubernetes HPA, SimPy).""",
        r"""All citations in Sections~I and~II have been corrected as listed in Table~\ref{tab:refs}. The revised paragraph containing the former references~[21] and~[22] is reproduced below.""",
        r"Section~I (pp.~1--2); Section~II-A--II-D (pp.~2--3); reference list (pp.~13--14).",
        r"""\begin{table}[H]
\centering
\caption{Citation and bibliography corrections (old and new reference numbers).}
\label{tab:refs}
\scalebox{.74}{
\begin{tabular}{llp{8.2cm}p{5.6cm}}
\toprule
\textbf{Old} & \textbf{New} & \textbf{Problem} & \textbf{Correction} \\
\midrule
""" + tab + r"""
\bottomrule
\end{tabular}}
\end{table}
""" + ex(r"Communication locality determines latency and scalability", r"without explicit objective weights.")))

    A(point("R1.7", "R1.7",
        r"""The irrelevant sections have been removed (R1.2). All data have been regenerated with a corrected simulator. Every scheduler runs on identical physics and the same random numbers, the learned components are trained on seeds disjoint from the evaluation seeds, and every number in Tables~IV--X is generated by a script from the per-seed result files. The numbers in the text were checked against the same files. Several submitted values could not be supported and have been withdrawn; Table~\ref{tab:delta} of this letter lists the headline values and their revised counterparts.""",
        r"""Section~IV has been rewritten. Section~IV-A states the simulator, the fairness rules, the topology, the workload, the baselines, the statistics and the reproducibility provisions. The simulator description is reproduced below.""",
        r"Section~IV-A (pp.~8--9); Sections~IV-B--IV-J (pp.~9--13).",
        ex(r"\emph{Simulator.} The evaluation uses a SimPy", r"over seeds.")))

    A(point("R1.8", "R1.8",
        r"""Both validations have been added. \emph{NSGA-II} has been compared with the exact Pareto front, obtained by enumeration, on 40 sub-problems recorded during a run, and with seven population and generation settings. The default setting recovers 97.2\,\% of the exact hypervolume and 67\,\% of the exact Pareto solutions; the population size, not the number of generations, limits accuracy. On the same fronts the knee point turns out to be a poor rule for deadlines, which explains why NSGA-II does not reduce deadline misses in the ablation. \emph{PID feedback} has been tested with a step load (1.0$\rightarrow$1.8$\rightarrow$1.0) against a PID without anti-windup, PI, P and no feedback, with a gain sensitivity. The results are reported as found: Stage~7 reduces misses, and anti-windup matters, but the integral and derivative terms do not help. The submitted error sign of the PID was also corrected (Eqs.~(13)--(14)).""",
        r"""Section~IV-E with Table~VII and Fig.~5, and Section~IV-F with Table~VIII and Fig.~6 have been added. The PID findings and the step-test table are reproduced below; the NSGA-II result is reproduced under AE.3.""",
        r"Section~IV-E, Table~VII, Fig.~5 (pp.~10--11); Section~IV-F, Table~VIII, Fig.~6 (p.~11); Section~III-F, Eqs.~(13)--(14) (pp.~6--7).",
        ex(r"Stage~7 reduces deadline misses.", r"a simpler controller would suffice.")
        + table(r"\caption{\color{blue}Step-load test of Stage~7")))

    # ---------------------------------------------------------------- R2
    A(r"\newpage" + "\n" + r"\section*{To Reviewer \#2}" + "\n" + r"\justifying{The authors thank Reviewer~\#2 for a detailed review, in particular for the energy, scale and configuration inconsistencies, which the authors had not detected.}" + "\n")
    A(point("R2.0", "R2.0 (summary)",
        r"""The authors thank the reviewer for the accurate summary. The quantitative results quoted in it (351.1~$\mu$s mean and 745.2~$\mu$s P99 latency, 0.65\,\% DMR, 161.7~tasks/s and near-linear scaling) belong to the submitted version and have been withdrawn and replaced by regenerated results. The four concerns listed at the end of the summary (unrelated sections, inconsistent energy and scale results, unclear configurations, and overstated claims) are addressed in R2.M1--R2.M5.""",
        r"""The abstract has been rewritten to report the regenerated results, including the unfavorable ones, and to describe the timing requirement as firm. The revised abstract is reproduced below.""",
        r"Abstract (p.~1).",
        ex(r"Supervisory control and data acquisition (SCADA) systems are moving", r"meeting its 0.5-s period up to 64 nodes.")))

    A(point("R2.S", "R2.S (strengths)",
        r"""The authors thank the reviewer. The statistical treatment has been kept and strengthened. Because all schedulers now share the random numbers of a seed, every comparison is a paired test over 30 seeds, Holm-corrected over the seven baselines and confirmed by a Wilcoxon test. The effect size is the paired $d_z$. Pairing removes the seed-to-seed variance of the workload, so $d_z$ is large for consistent differences, and the number of seeds on which DWDA wins is therefore reported as well. This also explains the unusually large Cohen's $d$ of the submitted Table~XI, which has been withdrawn.""",
        r"""The statistics paragraph has been added to Section~IV-A, and Table~V reports the paired comparison. The paragraph is reproduced below.""",
        r"Section~IV-A, paragraph ``Statistics'' (p.~9); Table~V (p.~9).",
        ex(r"\emph{Statistics.} Because all schedulers share", r"is therefore also reported.")))

    A(point("R2.M1", "R2.M1",
        r"""Both issues have been addressed. The unrelated Sections~IV-M--IV-Q have been removed (details under R1.2). The configurations are now defined unambiguously. \emph{DWDA} is the proposed scheme (Stages~1--7 with knee-point selection). \emph{DWDA-RL} replaces only the knee point of Stage~5 by PPO-chosen weights. The \emph{ablations} each replace one stage of DWDA. The label ``SD-SCADA (proposed)'' of the submitted tables no longer denotes the scheme. All configurations run on the same 30 seeds and appear side by side in Tables~IV--VI. The relationship is also now quantified: DWDA-RL is indistinguishable from DWDA (DMR difference $-0.01$~pp, $p=0.67$).""",
        r"""Section~III-I has been rewritten to define DWDA-RL relative to DWDA, and Section~IV-A defines all configurations (the latter is reproduced under AE.2). The definition in Section~III-I is reproduced below.""",
        r"Section~III-I (p.~7); Section~IV-A, paragraph ``Configurations'' (p.~8); Tables~IV--VI (pp.~9--10).",
        ex(r"DWDA-RL is an optional variant that replaces", r"now refers only to the architecture.")))

    A(point("R2.M2", "R2.M2",
        r"""The values were contradictory, and no change of workload or convergence condition reconciles them; both sets are withdrawn. The revision runs DWDA, DWDA-RL and the baselines in one experiment on the same workload and seeds, so a single table (Table~IV) holds the final values: P99 1331~$\mu$s and DMR 6.46\,\% for DWDA, and P99 1327~$\mu$s and DMR 6.45\,\% for DWDA-RL. As a clarification, DMR denotes the deadline miss ratio, the fraction of tasks whose end-to-end latency (sensing to actuation) exceeds the deadline; packet loss is not modelled.""",
        r"""The submitted Tables~III--V and~IX have been replaced by Tables~IV and~V (Table~IV is reproduced under R1.5). Section~IV-B reports the nominal comparison, and Section~IV-G reports the DWDA-RL result. The relevant passage of Section~IV-G is reproduced below.""",
        r"Section~IV-B, Tables~IV--V (p.~9); Section~IV-G, paragraph ``PPO (DWDA-RL)'' (pp.~11--12).",
        ex(r"\emph{PPO (DWDA-RL).} Fig.~\ref{fig:learning}(a)", r"the knee-point configuration is the proposed scheme.")))

    A(point("R2.M3", "R2.M3",
        r"""The reviewer's calculation is correct; the submitted Table~VIII violated $E=\bar{P}\,T$ and has been withdrawn. In the revision, the cluster power is integrated at the 0.1-s telemetry period over the 60-s evaluation window, so the average power, the total energy and the energy per task are consistent by construction. For example, DWDA's 195.2~W over 60~s gives the reported 11.71~kJ. The regenerated energy result is unfavorable to DWDA: it uses 8\,\% more energy than every baseline, because the deadline guard of Stage~7 keeps nodes that host critical classes at higher frequencies. The 10--48\,\% savings claim has been withdrawn, and the ablation shows that this energy is the price of the lower miss ratio.""",
        r"""The energy model of Section~III-H now states the integration and the identity $E=\bar{P}\,T$, and the energy results are reported in Table~IV and Section~IV-B. The two passages are reproduced below.""",
        r"Section~III-H (p.~7); Section~IV-B, second paragraph and Table~IV (p.~9); Section~IV-D, Table~VI (p.~10).",
        ex(r"and $\alpha_{\mathrm{dvfs}}$ \revised{$=(f_r^{\mathrm{cpu}}/f_{\max})^3$ is the DVFS scaling factor", r"satisfy $E = \bar{P}\,T$ by construction.}")
        + ex(r"Table~\ref{tab:main} also shows DWDA's two costs.", r"is withdrawn as well.")))

    A(point("R2.M4", "R2.M4",
        r"""The reviewer is correct: the ``Time@500'' values were not obtained by simulation at 500 nodes, and they have been withdrawn together with the 365.4~$\mu$s claim. All five scales, $n\in\{8,16,64,256,500\}$ compute nodes, are now simulated directly, and the control-plane time is measured in a separate sequential run; nothing is extrapolated. The terminology is now fixed. A \emph{node} is a compute node (edge or fog server). SDN/TSN switches and field devices are counted separately and are never called nodes, and Table~IX lists all three counts at every scale. The measured slow-loop time grows linearly (exponent 1.01). It meets the 0.5-s period up to 64 nodes and exceeds it from 256 nodes, which is stated as a limitation.""",
        r"""Section~III-B defines the entities. Section~IV-A gives the nominal topology with separate counts, and Section~IV-H with Table~IX and Fig.~8 replaces the submitted Section~IV-F and Table~VI. The two passages are reproduced below.""",
        r"Section~III-B, paragraph ``Entities'' (p.~3); Section~IV-A, paragraph ``Topology'' (p.~8); Section~IV-H, Table~IX, Fig.~8 (p.~12).",
        ex(r"\emph{Entities.} The term \emph{node} denotes", r"not a placement target for control tasks.")
        + ex(r"All five scales in Table~\ref{tab:scale} were simulated directly;", r"spends 16--24~$\mu$s and DQN 38--49~$\mu$s per task.")))

    A(point("R2.M5", "R2.M5",
        r"""The missing details have been added for every learned and optimized component. \emph{LSTM:} input features, window and horizon, decoder, network size (13,349 parameters), optimizer, learning rate, batch size, epochs, training data and seeds, frozen evaluation, fallback budget and measured accuracy. \emph{PPO:} the state vector, the action mapping, the reward with all constants, the network, every hyperparameter, the episode definition, the training seeds and the evaluation mode, together with the training curve. The same level of detail is given for the DQN baseline, NSGA-II, the PID controller and the simulator. The simulator, the training scripts, the seeds and the per-seed results are released with the paper.""",
        r"""Sections~III-D and~III-I have been extended with the implementation details, and Sections~IV-A and~IV-G report the training data and outcomes. The LSTM and PPO details are reproduced below.""",
        r"Section~III-D (pp.~4--5); Section~III-I (p.~7); Section~IV-A (pp.~8--9); Section~IV-G (pp.~11--12).",
        ex(r"\revised{and the forecast used by Stages~2--5 is the mean of $\hat{\mathbf{y}}$.", r"(0.4\,\% of $T_s$).}")
        + ex(r"\revised{\emph{State} (9 values, normalized):", r"(mean action) on the evaluation seeds.}")))

    A(point("R2.m1", "R2.m1",
        r"""Agreed. Closely related subsections have been merged. In Section~III, the seven one-stage subsections have become three (Stages~1--2, 3--5 and 6--7), and a system-model subsection has been added. In Section~IV, the seventeen subsections of the submitted version have become ten, organized by five research questions. In Section~II, the eight subsections have become five.""",
        r"""Sections~II, III and IV have been restructured as described. The research questions that organize Section~IV are reproduced below.""",
        r"Section~II (pp.~2--3); Section~III-D--III-F (pp.~4--7); Section~IV (pp.~8--13).",
        ex(r"It answers five questions:", r"how the control plane scales.")))

    A(point("R2.m2", "R2.m2",
        r"""The claim has been removed. The revision softens the novelty claim and positions DWDA against the closest work strand by strand (Section~II). Each strand states what DWDA adopts and how its problem differs, in particular that the cited edge schedulers place independent, stateless tasks. Instead of a qualitative feature table, the comparison is experimental: DWDA is evaluated against seven schedulers, including a learned DQN dispatcher, on identical workloads. This comparison shows that DWDA is not uniformly better.""",
        r"""The phrase ``the first unified scheduling framework'' has been removed from Section~I, and Section~II-E has been rewritten (reproduced under R1.0). The passage of Section~II-B that states the difference to the closest edge schedulers is reproduced below.""",
        r"Section~I, contribution list (p.~2); Section~II-B (p.~2); Section~II-E (p.~3).",
        ex(r"Latency-oriented task offloading has been studied for mobile edge computing", r"carries from one execution to the next.")))

    A(point("R2.m3", "R2.m3",
        r"""``AlgorSCADA'' was an undefined term and has been removed, together with the dangling comma; the incomplete keyword list has been replaced.""",
        r"""The Index Terms have been rewritten as reproduced below.""",
        r"Index Terms (p.~1).",
        ex(r"\revised{Software-defined SCADA, industrial control systems,", r"time-sensitive networking.}")))

    A(point("R2.m4", "R2.m4",
        r"""The surname is Okafor; ``Okfaor'' was a typographical error.""",
        r"""The byline of the manuscript has been corrected. The submission metadata will be corrected to ``Okafor'' in the resubmission form. The corrected byline reads: \textcolor{blue}{Love Allen Chijioke Ahakonye, Collins Izuchukwu Okafor, Dong-Seong Kim, \textit{Senior Member, IEEE}}.""",
        r"Byline (p.~1); submission metadata."))

    A(point("R2.m5", "R2.m5",
        r"""The duplicated comma has been removed. While correcting the header, the running head ``IEEE Internet of Things'' was also corrected to ``IEEE Internet of Things Journal''.""",
        r"""The byline now reads as quoted under R2.m4, and the running head has been corrected.""",
        r"Byline and running head (p.~1)."))

    A(r"""
\bigskip\hrule\bigskip
\noindent In summary, the revision removes the unrelated sections and corrects the citations. It replaces all results with regenerated ones obtained under a stated, fair methodology, adds the requested validations and implementation details, and narrows the claims to what the new evidence supports. All changes are marked in \textcolor{blue}{blue} in the revised manuscript.

\end{document}
""")
    return "".join(out)

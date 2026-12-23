# MSSP manuscript terminology

Apply this vocabulary when drafting or editing this manuscript, including captions, tables, and figure labels. When editing a figure generator elsewhere in the repository for this manuscript, use the same terminology in the figure it produces.

| Term | Use in this manuscript |
| --- | --- |
| Model parameters \(\mathbf m\) | The quantities updated by FWI. Use this term in the general method, which applies to both studies. Avoid *material model* for these quantities. |
| Wave-speed model | The spatial distribution of wave speed in the numerical study. Use *true wave-speed model* for the known synthetic target. |
| Thickness map \(h\) | Physical thickness in millimetres in the laboratory study. Use *log-thickness parameter* \(m\) for the optimisation variable and *reconstructed thickness map* for the inversion output. Avoid *thickness model*, which can refer to either quantity. |
| Forward model | The equations and physical assumptions used to predict waveforms. Specify *acoustic forward model* or *Mindlin plate model* where relevant. Use *solver* for the numerical implementation. |
| Initial estimate; current estimate; calibrated background | The starting values of the inversion parameters; the estimate available at the current stage; and the shared calibrated description of the plate used to initialise the laboratory inversions, respectively. When discussing illumination, identify which estimate its sensitivities are evaluated at. |
| Full-scan thickness map | The laboratory reconstruction from the dense scan used for comparison. Reserve *true model* for synthetic data with known ground truth. |
| Receiver positions; scan points | Use *receiver positions* for the design variables and *scan points* for locations actually measured by LDV. Distinguish the number of receivers from the number of positions measured over successive rounds. |
| Features | The collective term for D1–D4 and M1. Use *holes* for D1–D4 and *attached mass* for M1 when the distinction matters. |
| Source configuration | A combination of active transducers. Use *configuration* in compact labels. Distinguish this from repeated excitations for averaging and from acquisition rounds. |
| Receiver layout | The set of receiver positions in an acquisition round. Use *receiver* for the numerical and emulated arrays, and *sensor* for physical hardware or prior work where appropriate. |

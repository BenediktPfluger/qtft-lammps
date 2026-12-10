# References for the Materials and Methods section

Simulation of Qt–Ft agglomeration, HEK293T parameters of `01_simulate_hek_new_parameters.ipynb` (2026-12-10).

## 1. Key references

1. **Simulation engine.** Thompson AP, Aktulga HM, Berger R, *et al.* (2022). LAMMPS – a flexible simulation tool for
   particle-based materials modeling at the atomic, meso, and continuum scales. *Comput Phys Commun* 271, 108171.
   <https://doi.org/10.1016/j.cpc.2021.108171>
   Name the version (30 Sep 2026) and <https://www.lammps.org> in the text.
2. **Diffusion coefficients** (`D_qt_um2_per_s` = 0.3; `D_ft` from it by Stokes–Einstein). Delarue M, Brittingham GP,
   Pfeffer S, *et al.* (2018). mTORC1 controls phase separation and the biophysical properties of the cytoplasm by
   tuning crowding. *Cell* 174(2), 338–349. <https://doi.org/10.1016/j.cell.2018.05.042>
   40 nm particles in HEK293 cells: ≈ 0.5 µm²/s.
3. **Unbinding with calcium** (`k_off_ca_per_s` = 0.1). Török K, Cowley DJ, Brandmeier BD, Howell S, Aitken A,
   Trentham DR (1998). Inhibition of calmodulin-activated smooth-muscle myosin light-chain kinase by
   calmodulin-binding peptides and fluorescent (phosphodiesterase-activating) calmodulin derivatives. *Biochemistry*
   37(17), 6188–6198. <https://doi.org/10.1021/bi972773e>
   Affinity of an RS20-like 20-mer; ≈ 0.1–0.5 s⁻¹ is derived from it, not measured.
4. **Unbinding without calcium** (`k_off_free_per_s` = 1). Johnson JD, Snyder C, Walsh M, Flynn M (1996). Effects of
   myosin light chain kinase and peptides on Ca²⁺ exchange with the N- and C-terminal Ca²⁺ binding sites of
   calmodulin. *J Biol Chem* 271(2), 761–767. <https://doi.org/10.1074/jbc.271.2.761>
   Calcium release from calmodulin–peptide complexes: 0.1–2.9 s⁻¹.
5. **Calcium loading of calmodulin** (`ca_hill` = 3, `ca_K_uM` = 0.5). Helassa N, Zhang X-h, Conte I, *et al.* (2015).
   Fast-response calmodulin-based fluorescent indicators reveal rapid intracellular calcium dynamics. *Sci Rep* 5,
   15978. <https://doi.org/10.1038/srep15978>
   Calmodulin–RS20 in GCaMP3: K 0.33 µM, Hill coefficient 3.2.
6. **Calcium time course with optoCRAC** (`ca_tau_s` = 30). He L, Zhang Y, Ma G, *et al.* (2015). Near-infrared
   photoactivatable control of Ca²⁺ signaling and optogenetic immunomodulation. *eLife* 4, e10024.
   <https://doi.org/10.7554/eLife.10024>
   Decay t½ 25–35 s. The measured rise (t½ 23–36 s) and level (0.5–0.8 µM) differ from our 5 s and 1 µM: say so.

Computing time, in the acknowledgements: "The authors gratefully acknowledge the computational and data resources
provided by the Leibniz Supercomputing Centre (www.lrz.de)."

## 2. Additional references

### Method

- **Brownian dynamics:** Ermak DL, McCammon JA (1978). *J Chem Phys* 69(4), 1352–1360.
  <https://doi.org/10.1063/1.436761>
- **Rotation of the particles:** Ilie IM, Briels WJ, den Otter WK (2015). *J Chem Phys* 142(11), 114103.
  <https://doi.org/10.1063/1.4914322>
- **Association rate, if k_a is reported:** Collins FC, Kimball GE (1949). *J Colloid Sci* 4(4), 425–437.
  <https://doi.org/10.1016/0095-8522(49)90023-9>

### Further support for the parameters

- **K = 0.5 µM:** Atanasijevic T, *et al.* (2006). *PNAS* 103(40), 14707–14712.
  <https://doi.org/10.1073/pnas.0606749103> (calmodulin nanoparticles aggregate at ≈ 1.4 µM)
- **Unbinding without calcium:** Persechini A, White HD, Gansz KJ (1996). *J Biol Chem* 271(1), 62–67.
  <https://doi.org/10.1074/jbc.271.1.62>
- **Viscosity of the cytoplasm:** Kwapiszewska K, *et al.* (2020). *J Phys Chem Lett* 11(16), 6914–6920.
  <https://doi.org/10.1021/acs.jpclett.0c01748>
- **Resting calcium 0.1 µM:** Clapham DE (2007). *Cell* 131(6), 1047–1058.
  <https://doi.org/10.1016/j.cell.2007.11.028>
- **Qt encapsulin,** if not cited in the experimental methods: Giessen TW, *et al.* (2019). *eLife* 8, e46070.
  <https://doi.org/10.7554/eLife.46070>

### Only if used in a figure or result

- **OVITO** (renderings, cluster geometry): Stukowski A (2010). *Model Simul Mater Sci Eng* 18(1), 015012.
  <https://doi.org/10.1088/0965-0393/18/1/015012>
- **Clark–Evans index:** Clark PJ, Evans FC (1979). *Ecology* 60(2), 316–317. <https://doi.org/10.2307/1937660>
- **Ripley's K:** Ripley BD (1977). *J R Stat Soc B* 39(2), 172–192.
  <https://doi.org/10.1111/j.2517-6161.1977.tb01615.x>
- **Shape anisotropy κ²:** Theodorou DN, Suter UW (1985). *Macromolecules* 18(6), 1206–1214.
  <https://doi.org/10.1021/ma00148a028>
- **Fractal dimension of aggregates:** Lin MY, *et al.* (1989). *Nature* 339, 360–362.
  <https://doi.org/10.1038/339360a0>
- **Neuron simulations:** Opitz T, De Lima AD, Voigt T (2002). *J Neurophysiol* 88(5), 2196–2206.
  <https://doi.org/10.1152/jn.00316.2002>

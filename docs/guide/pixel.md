# From a pinned photodiode to a digital number

At 300 K the reference pixel delivers 6,719 electrons after a 100 ns transfer. Its unloaded diffusion swings 85.9 µV per delivered electron. Connecting the readout lowers the small-signal gain to 16.79 µV/e⁻ at the column with the IHP transistors. A 14-bit, 1 V converter then gives 3.636 e⁻/DN. These quantities refer to different points in the signal path.

```python
from electronsim import pixel

record = pixel.camera_record()                 # Uses IHP_PDK if set
wavelength_m, electrons_per_photon = record["qe"]
print(record["gain"], record["read_noise"])    # e⁻/DN, e⁻ rms
```

## Cross-section and operating conditions

`pixel.section()` describes one cross-section using the general region builder. The buried n implant occupies 2.5 × 2.5 µm² in plan. Its charge integral includes 2.5 µm perpendicular to the cross-section. The reference takes the 2.5 µm square storage area of the 2015 Pelamatti array and the 4.5 µm pitch of the earlier one. It combines dimensions from different devices. The 80 nm between the gate edge and the diffusion contact is an assumed spacer width. [Pelamatti et al. 2015, Fig. 1b and §II, pp. 1200–1201](https://hal.science/hal-01275212/document) · [Pelamatti et al. 2013, Fig. 1 and §I, p. 900](https://hal.science/hal-00854018/document)

The remaining reference masks and process values are assumptions. Coordinates below are in µm, measured from the left pixel boundary and downwards from the silicon surface. Densities are in cm⁻³. Rectangular implants replace the underlying doping. The final Gaussian adds donors.

| Region or boundary | Lateral interval | Depth interval | Doping or boundary condition |
|---|---:|---:|---|
| Epitaxial silicon | 0–4.50 | 0–4.00 | p, 3 × 10¹⁵ |
| Substrate contact layer | 0–4.50 | 4.00–4.25 | p⁺, 10¹⁸, ohmic back contact |
| Channel well and deeper field implant | 2.80–4.36 and 2.80–3.20 | 0–0.70 and 0.15–0.50 | p, 8 × 10¹⁶ and 2 × 10¹⁷ |
| Storage implant | 0.30–2.80 | 0.06–0.30 | n, 4 × 10¹⁶ |
| Pinning implant | 0.30–2.70 | 0–0.06 | p⁺, 3 × 10¹⁸ |
| Transfer gate | 2.70–3.12 | −0.007–0 | 7 nm oxide, gate barrier 0.15 V |
| Floating diffusion | 3.12–3.74 | 0–0.15 | n⁺, 3 × 10¹⁸, ohmic contact from 3.20 to 3.74 |
| Isolation oxide | 0–0.14 and 4.36–4.50 | 0–0.32 | Insulating sides |
| Threshold adjustment | window 2.78–2.92 | peak at 0.12 | n, 10¹⁷ peak, Gaussian depth 0.09 and lateral straggle 0.11 |
| Front interface over well | 0.30–2.70 | 0 | Midgap surface generation velocity 5 cm/s, zero fixed charge |

The front oxide spans x = 0.14–3.20 µm. The additive threshold implant is confined to x = 0.30–3.12 µm and the top 0.30 µm of silicon. The rectangular reference storage and pinning implants correspond to sheet doses of 9.6 × 10¹¹ and 1.8 × 10¹³ cm⁻² before the additive threshold implant. The calculation uses Boltzmann statistics, full dopant ionization, low-field electron/hole mobilities of 1000/350 cm²/(V·s), velocity saturation and 100 µs bulk SRH lifetimes for both carriers. The substrate is at 0 V. The diffusion resets to 2.5 V. The transfer gate goes from −0.5 to 3.3 V on a 100 ps edge. The local threshold implant lowers the exit barrier while leaving a barrier under the closed gate. Use `--no-adjustment` to examine its contribution. [General region and contact inputs](device-simulation.md#rectangular-cross-sections)

![Empty pinned well and the potential along its transfer path](../img/pixel-potential.png)

## Charge storage and transfer

Pinning voltage here is the difference between the midwell potentials at full depletion and thermal equilibrium. Full depletion references electrons to the reset drain and holes to the body. The escape barrier is the smallest drop in electrostatic potential along any silicon path between the midwell and diffusion. The table shows spatial refinement at 300 K. The illuminated entries use stationary 650 nm flux at the clear aperture.

| Quantity | 1× | 2× | 3× | 4× |
|---|---:|---:|---:|---:|
| Pinning voltage, V | 0.370 | 0.325 | 0.314 | 0.311 |
| Escape barrier with closed gate, eV | 0.837 | 0.812 | 0.809 | 0.808 |
| Escape barrier with gate at 3.3 V, eV | 0.0386 | 0.0294 | 0.0246 | 0.0241 |
| Equilibrium well, e⁻ | 10,358 | 8,973 | 8,638 | 8,513 |
| Well at 10¹² photons/(cm²·s), e⁻ | 7,515 | 6,719 | 6,543 | 6,507 |
| Well at 10¹⁶ photons/(cm²·s), e⁻ | 16,993 | 15,955 | 15,721 | 15,660 |

The 4× equilibrium well is 3,405 e⁻ per µm of width. An abrupt-junction depletion calculation gives 7,726 electrons and 0.271 V, or 9% and 13% below the 4× results. It omits the lateral threshold implant. Balancing optical generation against thermionic escape, with the two junctions' depletion capacitance, predicts 8,384 and 14,361 e⁻ at the two fluxes. At low flux that is 28% above the 3× result. The well capacitance and the width of the conducting escape path both change as the well fills.

![Equilibrium and illuminated capacities, and dark charge accumulation versus temperature](../img/pixel-capacity-dark.png)

The transfer transient ends illumination, releases the reset contact and pulses the gate. The reported residual is measured after the gate returns low. Independent integrals on each side of the low-gate saddle count electrons leaving storage and arriving on the sense side, including conduction into its metal. Counting the metal alone misses charge under the transfer gate.

| Pulse and initial packet, 2× grid | Arrived, e⁻ | Left in storage, e⁻ | FD swing per collected e⁻ |
|---|---:|---:|---:|
| 2.5 V, 2 ns, dark initial state | 658 | 1,571 | 89.0 µV |
| 3.3 V, 2 ns, 10¹² photons/(cm²·s) | 4,848 | 1,871 | 86.7 µV |
| 3.3 V, 100 ns, same light | 6,719 | 0.000015 | 85.9 µV |
| 3.3 V, 100 ns, 10¹⁶ photons/(cm²·s) | 15,959 | 0.0092 | 82.1 µV |

The nominal packet balances to 0.00027 e⁻. Integrating the biased diffusion capacitance predicts the isolated diffusion voltage swing for the three 100 ns packets within 0.13%. The 100 kHz AC gain at reset is 88.59 µV/e⁻ on the 2× grid and 92.62 on the 4× grid. A bottom-plus-sidewall depletion estimate predicts 160 µV/e⁻ at 2.5 V. It omits the gate and the fringing fields around the diffusion.

Short-pulse lag is mesh-sensitive. At 2.5 V for 2 ns with dark initial conditions the residual fraction is 97.5%, 86.8%, 78.8%, 70.5% and 61.0% on 0.5× through 3× grids. The last change is 9.5 percentage points. For the nominal illuminated 100 ns pulse, 0.5×, 1×, 1.5× and 2× deliver 6,298, 7,515, 6,587 and 6,719 e⁻. The saved camera card uses the 97 × 75 grid where voltage, charge, optical response and dark rate were extracted together.

![Gate pulse, diffusion voltage and transferred charge over time](../img/pixel-transfer.png)

## Dark charge and quantum efficiency

A dark exposure closes the transfer gate, allows 100 ns for settling and differences the carrier population over 10 µs. At 300 K the pinned and unpinned wells collect 156.9 and 234.6 e⁻/s on the 2× grid, and 155.2 and 225.3 on the 3× grid. Between 250 and 330 K the 2× rates increase from 0.955 to 2,550 and from 1.507 to 3,317 e⁻/s. The apparent Arrhenius activation energies are 0.692 and 0.677 eV. The 290–310 K slopes give local doubling intervals of 7.645 and 7.857 K. An empty-well generation-width estimate at 300 K gives 148 e⁻/s pinned and 335 unpinned, including 73 e⁻/s from the exposed interface. Surface occupancy and the probability of collection both vary across the pixel.

For QE, two adjacent pixels share the epilayer. Illuminate one opening, subtract each drain's dark current and divide by the incident photon rate. The assumed front transmission is 0.74, 0.90, 0.88 and 0.82 at 400, 550, 800 and 1000 nm, linearly interpolated between points. Of the collected electrons, the neighbour receives 0.0019% at 400 nm, 4.43% at 500 nm and 14.55% at 1000 nm (3× values 0.0019%, 4.47% and 14.66%). Beer–Lambert absorption over 4 µm predicts the sum to 1.13% across these wavelengths. An analytic lateral diffusion estimate overstates blue sharing by a factor of 40, where junction fields and isolation dominate. The unfiltered flat-field camera record includes the clear area fraction (2.5/4.5)² and charge exchanged with a like neighbour.

![External QE and the neighbouring pixel's fraction of the collected charge](../img/pixel-spectrum.png)

## Sampled readout

The transfer transistor is represented by the device-measured packet. Its integral drives the nonlinear diffusion charge, obtained by integrating the AC capacitance piecewise in voltage. A reset MOSFET, source follower and row-select MOSFET drive the column. The assumed circuit has a 2 MΩ reset-path resistance, 5 fF of extra diffusion loading, a 4 µA current mirror and 25 fF column load. Buffered 2 kΩ sampling switches charge two 4 pF hold capacitors 240 ns apart in a 512 ns frame. The converter digitizes their difference. All converter results assume independent subtractive dither. Unless stated, the converter has a 1 V span with zero signal at half scale and unity gain after the column. [Converter settings](#converter-settings) change these. Set `IHP_PDK` for the foundry's 3.3 V transistors, or leave it unset for the Level-1 circuit.

| Equivalent input noise, e⁻ rms | IHP single | IHP CDS | Level-1 single | Level-1 CDS |
|---|---:|---:|---:|---:|
| Reset path | 36.13 | 1.59 | 34.98 | 0.30 |
| Source follower, thermal | 4.78 | 6.74 | 4.59 | 6.43 |
| Source follower, flicker | 4.15 | 4.19 | 0.39 | 0.40 |
| Column and sampling | 6.29 | 8.77 | 6.16 | 8.66 |
| 14-bit quantization | 1.05 | 1.05 | 0.96 | 0.96 |
| **Quadrature total** | **37.23** | **11.98** | **35.83** | **10.84** |
| Digitized transient ensemble ± standard error | 37.21 ± 0.76 | 12.02 ± 0.30 | 35.22 ± 0.68 | 10.66 ± 0.22 |

The single-sample reset estimate √(kTC)/q is 36.04 e⁻ with the kit and 34.66 e⁻ with Level-1. Double sampling removes most reset noise. Independent high-frequency noise in the two samples adds in variance. The single-pole white-noise check uses 2σ²[1 − exp(−Δt/τ)] for instantaneous samples and integrates the actual switch aperture for the held samples. For τ of 20 ns, 240 ns and 1 µs, the finite-aperture result agrees with periodic sampled noise within 0.021%. In the IHP column-only check, halving the timestep gives 147.2580 µV CDS from periodic analysis against 147.2585 ± 0.0006 µV in paired nonlinear transients at fixed flicker bandwidth.

The photon-transfer curve uses Poisson photocharge, clipping at the measured full well, the nonlinear sampled circuit transfer, read noise and quantization. With 131,072 exposures per level the IHP slope yields 3.6353 ± 0.0057 e⁻/DN against 3.6356 from the circuit. For Level-1 the corresponding values are 3.3365 ± 0.0050 and 3.3373. The IHP read floor is 10.86 DN², the shot/read crossover is near 143 e⁻, and saturation returns the variance to the read floor. At full well the column falls 0.126% below its small-signal line with IHP and 0.289% with Level-1.

![Digitized variance against mean DN through the read-noise, shot-noise and saturation regimes](../img/pixel-photon-transfer.png)

## Laboratory full-well measurements

Pelamatti et al. measured the saturation output at two incident fluxes while sweeping the low transfer-gate voltage at room temperature. The 2013 paper gives a 4.5 µm pitch and a conversion factor of about 70 µV/e⁻. The simulation uses the reference section at 300 K and counts the stationary population under the storage implant. The paper measures the charge after readout. On the reference device the 100 ns transfer delivers the nominal stationary packet to within one electron. Illumination wavelength, optical stack and photodiode size for these measurements are unspecified. The comparison assumes 650 nm, unit transmission into the storage opening and the 2.5 µm square storage area of the reference, while the measured flux is the one arriving at the sensor. The table reads Fig. 6 to about 0.15 ke⁻. [2013 device and method, Fig. 1 and §I, p. 900 and gate sweep, Fig. 6, p. 902](https://hal.science/hal-00854018/document)

| Gate off voltage | Measured at 2.27 × 10¹² | Simulated | Measured at 1.72 × 10¹³ | Simulated |
|---:|---:|---:|---:|---:|
| −0.5 V | 9,420 | 7,416 | 10,400 | 9,239 |
| 0 V | 8,920 | 66 | 10,060 | 310 |
| +0.5 V | 4,680 | <0.01 | 5,780 | <0.01 |

Flux is in photons/(cm²·s), capacity in electrons. The model reproduces the increase in capacity with flux, but its gate opens too early. At 0 V it loses 99.3% and 96.9% of the respective measured capacities. A separate readout at 0 V and the lower flux delivers 65.615 of the 65.616 stored electrons. The shortfall is already present before transfer. This points to the assumed gate work function and lateral channel implants, which determine electron escape.

A second comparison uses the 2015 array's 7 µm pitch, 2.5 µm square storage area and 0.7 µm long, 2.5 µm wide gate. Its storage slab is 280 nm thick with 3.4 × 10¹⁶ donors/cm³ and 10¹⁸ acceptors/cm³ above it. Those concentrations and thickness are the authors' parameters fitted to equilibrium full well. Their separate pinning-voltage fit used 2.4 × 10¹⁶ donors/cm³. Here every condition uses the same 3.4 × 10¹⁶ value. A control keeps the original 0.42 µm gate. All other process, optical and electrical assumptions carry over. The paper's electron counts are the mean array output divided by a conversion factor of about 20 µV/e⁻, which it gives with a 10% standard deviation across the array. For Figs. 6 and 8 it gives the gate's off state only as accumulated. The simulation uses −0.5 V. [2015 geometry, Fig. 1b and §II, pp. 1200–1201 and pinning and equilibrium fits, Figs. 4 and 6, pp. 1202–1203](https://hal.science/hal-01275212/document)

At 323 K the 0.7 µm model holds 13.35 ke⁻ in equilibrium, compared with about 21.5 ke⁻ measured. At 353 K the corresponding values are 15.18 and 22.45 ke⁻. The rise with temperature is in the measured direction. The pinning potential rises from 0.473 V at 293 K to 0.569 V at 353 K, versus 0.63 to 0.70 V on the authors' fitted line. Their measured points at 295 and 333 K read 0.63 and 0.68 V. The authors extract pinning from an electrical injection characteristic. The simulated number uses the midwell electrostatic potential difference. These extraction methods and the assumed implant profiles both affect the comparison. [Equilibrium and pinning measurements, Figs. 4 and 6, pp. 1202–1203](https://hal.science/hal-01275212/document)

The following pairs are **measured / simulated** well capacities in thousands of electrons. With the gate accumulated, increasing flux raises the well in both measurement and model. At low flux each has a minimum near the middle tested temperature. The measured well exceeds the 0.7 µm model by 9.1–13.7 ke⁻ across the grid. Reading uncertainty is approximately 0.3 ke⁻. [Temperature and incident-flux sweep, Fig. 8, p. 1203](https://hal.science/hal-01275212/document)

| Temperature | 1.3 × 10¹⁰ photons/(cm²·s) | 1 × 10¹¹ | 7.2 × 10¹¹ |
|---|---:|---:|---:|
| 293 K | 25.0 / 12.5 | 27.4 / 14.3 | 29.8 / 16.1 |
| 323 K | 22.0 / 11.7 | 23.3 / 12.9 | 25.4 / 14.7 |
| 353 K | 22.5 / 13.3 | 22.6 / 13.4 | 23.0 / 13.9 |

At 343 K and the lower flux, using the disclosed 0.7 µm gate raises the 0 V result from 3.51 to 7.76 ke⁻. It still falls 74% below the measured 29.4 ke⁻. A 100 ns readout of the 0 V, lower-flux state delivers 7.193 ke⁻, leaves 0.572 ke⁻ in storage and settles the diffusion at 1.894 V. Comparing the delivered packet directly with the measured 29.4 ke⁻ gives a 76% deficit. At +0.5 V the stationary discrepancies exceed 98% in all three conditions. The model's stronger gate leakage and lower equilibrium capacity contribute separately. The measured implants, surface potentials and three-dimensional storage boundaries would help distinguish the causes. [Gate sweeps under illumination, Fig. 11, p. 1204](https://hal.science/hal-01275212/document)

| Temperature and flux in photons/(cm²·s) | −0.5 V | 0 V | +0.5 V |
|---|---:|---:|---:|
| 343 K, 3 × 10¹⁴ | 30.6 / 20.5 | 29.5 / 7.76 | 19.5 / 0.13 |
| 343 K, 1.4 × 10¹⁵ | 32.6 / 22.5 | 31.6 / 9.12 | 21.8 / 0.38 |
| 363 K, 1.4 × 10¹⁵ | 29.9 / 21.6 | 29.1 / 9.02 | 20.2 / 0.39 |

## A green photosite from a flown camera

The Aalto-1 spectral imager used a colour CMOSIS CMV4000. Its first spectral images in orbit were taken in August 2017. The commercial data sheet provides the following sensor-level checks. The published flight description identifies the detector family. The epitaxial option, transfer implants and analog bias settings of the flight unit remain unspecified. [Näsilä, §4.1, p. 15](https://aaltodoc.aalto.fi/bitstreams/ec343c8f-62b3-46a0-9926-6fe5d6f6f8af/download#page=25) · [Mughal et al., in-orbit results, §4.3](https://arxiv.org/abs/2101.07722)

The surrogate interprets the 42% fill factor without microlenses as a square 3.564 µm storage opening on a 5.5 µm pitch. It takes E5 to mean 5 µm of epi. The manufacturer identifies the standard E5 and thick-epi E12 variants. The assumed optics send 90% of incoming light to the opening. A Gaussian green filter peaks at 80% transmission at 540 nm with a 100 nm full width at half maximum. The front-surface table and silicon absorption then act on the transmitted flux. The flat-field calculation treats adjacent filters as alike. A real Bayer array also exchanges charge among different colours. [CMV4000 DS000728 v8-01, Table 7, p. 16 and Figs. 6–7, pp. 19–20](https://look.ams-osram.com/m/5ddf0ec561bcbdcc/original/CMV4000-Global-shutter-CMOS-image-sensor-for-machine-vision.pdf)

The 10-bit reconstruction uses the reference pixel's 1 V ADC span and unity post-column gain. Its transfer is the same 100 ns pulse after stationary illumination at 10¹² photons/(cm²·s) at the aperture. The commercial circuit uses pipelined global-shutter storage. Its extra memory node, proprietary column gain and spectral coating are outside this reconstruction. Dark and noise comparisons use a 298.15 K die temperature. The manufacturer's 13 e⁻ noise figure is in the analog domain. Compare it with the simulated CDS before quantization. [Architecture and electro-optical conditions, Table 7, p. 16](https://look.ams-osram.com/m/5ddf0ec561bcbdcc/original/CMV4000-Global-shutter-CMOS-image-sensor-for-machine-vision.pdf)

| Typical value and its surrogate | CMV4000 typical | IHP surrogate | Level-1 surrogate |
|---|---:|---:|---:|
| Pitch, µm | 5.5 | 5.5 | 5.5 |
| Full well, e⁻ | 13,500 | 15,274 | 15,274 |
| Conversion gain, e⁻/DN | 13.33 | 63.67 | 58.87 |
| Analog CDS noise, e⁻ rms | 13 | 12.82 | 11.66 |
| Digitized CDS noise, e⁻ rms | 13.56, derived | 22.41 | 20.61 |
| Conversion gain with the range set from full well, e⁻/DN | 13.33 | 15.10 | 15.05 |
| Digitized CDS noise with that range, e⁻ rms | 13.56, derived | 13.54 | 12.44 |
| Dark rate, e⁻/s/pixel | 125 | 274.5 | 274.5 |
| Dark doubling interval, K | 6.5 | 7.69 | 7.69 |

The data sheet gives typical values at room temperature. It states a die temperature of 25 °C for the dark signal alone, and the 10-bit mode at unity gain for the conversion gain alone. The commercial conversion gain is published as 0.075 DN/e⁻. Its reciprocal gives the value above. Combining the published analog noise with one ideal 10-bit quantizer at that gain gives 13.56 e⁻ rms. The manufacturer specifies the analog noise alone. The modeled diffusion falls from 2.5 to 1.594 V during readout, or 59.35 µV per delivered electron. Its independently integrated AC capacitance predicts 15,287 e⁻, within 0.09% of the transient packet. The loaded IHP column gives only 15.34 µV/e⁻, and a converter step corresponds to 4.78 times as many electrons as in the commercial sensor. Quantization alone then contributes 18.38 e⁻ rms. [CMV4000, Table 7, p. 16](https://look.ams-osram.com/m/5ddf0ec561bcbdcc/original/CMV4000-Global-shutter-CMOS-image-sensor-for-machine-vision.pdf)

That difference comes from the assumed converter range and not from the pixel. The simulated full well spans 0.233 V at the column. The assumed converter has a 1 V range with zero signal at half scale, so the full well reaches 239 of the 512 codes above zero. In the sensor the slope of the converter's ramp is a register setting, raised during calibration until saturated pixels read full scale, and the typical values put the full well at 1,012 codes (13,500 e⁻ × 0.075 DN/e⁻). Rerun with the range set from the simulated full well and zero signal at code 16 (`--full-well-margin 0 --pedestal 16`), the same analog chain gives 15.10 e⁻/DN, 4.36 e⁻ of quantization and 13.54 e⁻ digitized with the IHP column, and 15.05, 4.34 and 12.44 with Level-1. These are the last two rows of the table. The pedestal of 16 codes is a choice made here and leaves 1,008 codes for the signal; with zero signal at code 0 the step would be 14.86 e⁻/DN. For that setting the digitized photon-transfer slope returns 15.092 ± 0.022 e⁻/DN with 131,072 exposures per level, and four sets of 128 noisy transients give 13.13 ± 0.31, 13.20 ± 0.25, 13.53 ± 0.31 and 13.95 ± 0.32 e⁻. The analog noise, 12.82 against 13 e⁻, compares a four-transistor column with assumed component values with a global-shutter pixel that samples inside the pixel, at a gain setting the sheet does not state for that number. The closeness is not evidence for the readout model. [CMV4000, §7.6.1.2, p. 69 and §8.2.1, p. 80](https://look.ams-osram.com/m/5ddf0ec561bcbdcc/original/CMV4000-Global-shutter-CMOS-image-sensor-for-machine-vision.pdf)

The 30 × 25, 57 × 43 and 113 × 85 meshes deliver 13,212, 16,690 and 15,274 e⁻. The last refinement changes full well by 8.5%, against a 13.1% difference from the data sheet on the finest grid. The sheet states no light level or criterion for its full well. The simulated one is for 10¹² photons/(cm²·s) and rises with flux. The CPU and a physical Vulkan adapter both took 258 accepted steps on that grid. Their final delivered charges differ by 0.0000011 e⁻ and their diffusion voltages by 0.094 nV. The dark rate is 2.20 times the typical value. The unmeasured lifetime, interface generation velocity and depleted volume enter that prediction, and it counts the photodiode alone, while the sheet's dark signal belongs to the complete pixel with its storage node. The electronic gain depends on the unreported node loading, output amplifier and ADC span. These quantities were held fixed across comparisons. [Commercial operating conditions and typical values, Table 7, p. 16](https://look.ams-osram.com/m/5ddf0ec561bcbdcc/original/CMV4000-Global-shutter-CMOS-image-sensor-for-machine-vision.pdf)

At 540 and 550 nm the simulated green QE is 61.8% and 60.1%, compared with approximately 45.3% and 44.7% in the data sheet. At 800 nm the measured response rises to approximately 15.5%, while the Gaussian filter transmits effectively zero there. The 1× and 2× device grids give green peaks of 61.82% and 61.81%. The visible and near-infrared discrepancies exceed the mesh effect by orders of magnitude. They identify a limit of the assumed filter and microlens model. The 60% value at 550 nm in Table 7 is the broadband response with microlenses. The comparison uses the **green** trace from Fig. 6. [CMV4000, Table 7, p. 16 and Fig. 6, p. 19](https://look.ams-osram.com/m/5ddf0ec561bcbdcc/original/CMV4000-Global-shutter-CMOS-image-sensor-for-machine-vision.pdf)

![Measured and simulated full well at two fluxes, temperature dependence and CMV4000 green QE](../img/pixel-published.png)

## Running the example

```sh
python examples/pixel.py well --refine 2 --flux 1e12
python examples/pixel.py well --photosite pelamatti-2015 --temperature 323 --refine 2
python examples/pixel.py transfer --refine 2 --high 3.3 --width 1e-7 --flux 1e12
python examples/pixel.py dark --refine 2 --dark-exposure 1e-5
python examples/pixel.py optics --refine 2
python examples/pixel.py readout
python examples/pixel.py ensemble --runs 128
python examples/pixel.py photon-transfer
python examples/pixel.py record --photosite cmv4000-green
python examples/pixel.py record --photosite cmv4000-green --full-well-margin 0 --pedestal 16
```

`record` reads the bundled device extraction and solves the column. To regenerate the capacitance, dark exposures, spectrum and pulse from silicon, use `python examples/pixel.py extract --photosite cmv4000-green --refine 2 > green.json`, then `python examples/pixel.py record --card green.json`. A fresh extraction includes several transport transients. The `optics` case reports the lit and neighbouring diffusion currents per photon arriving at the clear opening. The `record` case reports flat-field external QE with the selected photosite’s fill factor or microlens and filter. [Runnable example](../../examples/pixel.py)

| Camera field | Meaning |
|---|---|
| `qe` | Two lists. Ascending wavelength in metres and electrons collected per incident flat-field photon |
| `pitch` | Pixel pitch in metres |
| `full_well` | Electrons delivered by the specified illuminated saturation and transfer protocol |
| `read_noise` | Digitized CDS noise in equivalent input electrons rms |
| `dark`, `reference_temperature` | Collected dark electrons per second per pixel, and die temperature in K |
| `doubling_temperature` | Local doubling interval in K from dark exposures 10 K either side of the reference |
| `gain`, `bits` | Small-signal electrons per DN, and ADC resolution |
| `pedestal` | ADC code of zero signal |

To form a mean signal for one exposure, multiply integrated incident photons per wavelength bin by the corresponding QE, sum, add dark rate times exposure, and clip at full well. Convert the resulting electrons to DN with the record's gain, add the pedestal and clip to the codes of the converter. The detailed column example also resolves curvature, noise and converter clipping.

## Converter settings

The pixel card carries four converter settings, and `camera_record` accepts the same names.

| Setting | Meaning | Default |
|---|---|---|
| `bits` | ADC resolution | The card's: 14 for the reference pixel, 10 for the green photosite |
| `adc_span` | ADC input range in volts | 1 |
| `analog_gain` | Voltage gain between the sampled column and the ADC | 1 |
| `pedestal` | ADC code of zero signal | Half scale |

```python
from dataclasses import replace
from electronsim import pixel

green = pixel.reference_card("cmv4000-green")
record = pixel.camera_record(green, pedestal=16, full_well_margin=0.)   # 15.10 e⁻/DN with IHP_PDK set
doubled = replace(green, analog_gain=2.)                                 # a card for the column functions
```

`full_well_margin` replaces `adc_span`. It solves the column for an empty and a full packet and sets the span so that a full packet reads 1/(1 + margin) of the codes above the pedestal. The example applies the same settings to its column functions. It takes `--bits`, `--adc-span`, `--analog-gain`, `--pedestal` and `--full-well-margin` in its `readout`, `ensemble`, `photon-transfer` and `record` cases, and `readout` prints how many codes the full-well signal covers.

The gain is an ideal multiplier. It adds no noise and has no bandwidth, so a gain of two acts exactly as half the span. The converter clips at code 0 and at its top code. A pedestal of a few standard deviations of the read noise, in codes, keeps dark frames off the lower clip. The noise budget and the record do not model clipping; the `ensemble` and `photon-transfer` cases do. The photon-transfer fit keeps to levels below 80% of the full well or of the charge that reaches the top code, whichever is smaller.

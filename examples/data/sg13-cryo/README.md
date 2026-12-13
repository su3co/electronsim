# IHP SG13G2 LV MOSFET extrapolation

These two electronsim cards come from 2-D device grids calibrated to the 27 °C measured transfers in the Apache-2.0 IHP SG13G2 open kit. The reference DUTs are 10 µm wide, with drawn lengths of 10 µm and 0.13 µm. Each card represents the 0.13 µm device and scales its current and charge with total width. The kit snapshot has cornerMOSlv.lib revision 200310 (SHA-256 `03d505847c880d233b341be115a1e5460edf4d8e9b3e8a7df791a52fa4455d67`) and process specification revision 1.2. [IHP Open PDK](https://github.com/IHP-GmbH/IHP-Open-PDK)

The card fit uses simulated transfer and output currents and quasi-static gate capacitance at 300, 77 and 4.2 K. The two cold temperatures extrapolate below the kit's lowest measured temperature of 233 K. Reported warm fit errors and the external cryogenic comparison determine how these cards can be used. [Calibration, validation and limits](../../../docs/guide/device-simulation.md#re-centring-the-sg13g2-low-voltage-mosfets)

The 3 meV mobile tail and the integrated density and peak of the edge states come from a 28 nm bulk nMOS study. The simulator represents the in-gap half of the reported Gaussian by an exponential with the same peak and integral. Applying these numbers to 130 nm SG13G2 and reflecting the edge distribution for pMOS are assumptions. The kit provides no SG13G2 cold tail or trap-density measurement. [Beckers, Jazaeri and Enz, Fig. 4](https://arxiv.org/abs/2309.13667)

To regenerate, run `python examples/cryo_recenter.py --pdk DIR --calibrate OUTPUT` and then `python examples/cryo_recenter.py --pdk DIR --extract OUTPUT`.

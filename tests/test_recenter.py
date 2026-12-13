import os
from pathlib import Path

import numpy as np
import pytest
from electronsim.mdm import measurements, read_mdm


def test_mdm_uses_recorded_voltages_and_preserves_signed_terminal_current(tmp_path):
    path = tmp_path/"SG13_pmos~example~dc_idvd~233K.mdm"
    header = "\n".join(f'MAIN.{k} "{v}"' for k,v in
                       dict(W="2u", L="130n", AD="2p", AS="2p", PD="1u", PS="1u", M="1", NF="1").items())
    path.write_text(f'BEGIN_HEADER\nICCAP_VALUES\nTEMP "-40 " \n{header}\nEND_HEADER\n'
                    'BEGIN_DB\nICCAP_VAR vs 0\nICCAP_VAR vg -0.7\nICCAP_VAR vb 0.2\n'
                    '#vd ib id\n0 0 1e-12\n-0.3 0 -2e-5\nEND_DB\n')
    m = read_mdm(path)
    assert m.polarity == "p"
    assert (m.temperature, m.width_um, m.length_um) == pytest.approx((233.15, 2., .13))
    np.testing.assert_equal(m.curves[0]["volts"], [[0., -.7, 0., .2], [-.3, -.7, 0., .2]])
    np.testing.assert_equal(m.curves[0]["id"], [1e-12, -2e-5])
    path.write_text(path.read_text().replace("END_DB", ""))
    with pytest.raises(ValueError, match="incomplete"):
        read_mdm(path)


@pytest.fixture
def pdk():
    root = Path(os.environ.get("IHP_PDK", ".work/pdk/ihp-sg13g2")).resolve()
    if not (root/"libs.doc/meas/MOS").is_dir():
        pytest.skip("set IHP_PDK to the SG13G2 kit with MOS measurements")
    return root


@pytest.mark.parametrize("polarity,code", [("n", "S540_2"), ("p", "S548_2")])
def test_measured_low_drain_transfer_agrees_with_the_report_plot(pdk, polarity, code):
    sign = 1 if polarity == "n" else -1
    files = [m for m in measurements(pdk, polarity) if code+"~dc_idvg~300K" in m.path.name]
    assert len(files) == 1
    m = files[0]
    assert m.temperature == pytest.approx(300.15)
    curve = next(c for c in m.curves if c["volts"][0, 0] == sign*.05 and c["volts"][0, 3] == 0)
    i = np.argmin(abs(curve["volts"][:, 1] - sign*1.35))
    # Read from the measured markers at the end of the zero-body-bias
    # traces on pages 70 (nMOS) and 64 (pMOS) of the kit's LV reports.
    assert sign*curve["id"][i]*1e6 == pytest.approx(840 if sign == 1 else 250, rel=.05)


def test_psp_baseline_uses_measured_geometry_bias_sign_and_temperature(pdk):
    import runpy
    from electronsim import Circuit
    example = runpy.run_path(str(Path(__file__).resolve().parents[1]/"examples/cryo_recenter.py"))
    library = pdk/"libs.tech/ngspice/osdi/psp103.osdi"
    if not library.is_file():
        pytest.skip("PSP 103 OSDI library is absent")
    path = next((pdk/"libs.doc/meas/MOS/SG13_pmosXm1Y3").glob("*10u0_L0u13*~dc_idvg~233K.mdm"))
    m = read_mdm(path)
    curve = m.curves[0]
    drain, gate, source, body = curve["volts"][-1]
    point = Circuit(f'''.lib "{pdk}/libs.tech/ngspice/models/cornerMOSlv.lib" mos_tt
.temp -40
Vd d 0 {drain}
Vg g 0 {gate}
Vs s 0 {source}
Vb b 0 {body}
Xd d g s b sg13_lv_pmos w=10u l=130n ng=1 ad={m.instance["ad"]} as={m.instance["as"]} pd={m.instance["pd"]} ps={m.instance["ps"]}
''', osdi=[str(library)]).op()
    simulated = example["psp_current"](pdk, library, m, curve)
    assert simulated[-1] < 0
    assert simulated[-1] == pytest.approx(-point["i(vd)"], rel=1e-6)

import os
from pathlib import Path
import shutil
import sys

import pytest

from electronsim import liberty


EXAMPLES=Path(__file__).resolve().parents[1]/"examples"


def test_side_inputs_sensitise_both_ends_of_a_nonunate_transition(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    from cryo_design_path import compatible_states, side_states
    lib=liberty.loads('''library (x) { cell (xor2) {
        pin (A) { direction : input; } pin (B) { direction : input; }
        pin (Y) { direction : output; function : "A ^ B"; }
    } }''')
    cell=lib.group("cell","xor2")
    assert list(side_states(cell,"A","Y",1,0))==[{"B":1}]
    assert list(side_states(cell,"A","Y",0,0))==[{"B":0}]
    assert compatible_states([[{3:0},{3:1}],[{3:1}]])[3]==1
    assert compatible_states([[{3:0}],[{3:1}]]) is None


def test_a_flip_flop_on_a_net_keeps_its_clock_low_and_its_reset_off(monkeypatch):
    import random
    monkeypatch.syspath_prepend(str(EXAMPLES))
    from cryo_design_path import quiet_inputs
    lib=liberty.loads('''library (x) { cell (flop) {
        ff (IQ, IQN) { clocked_on : "CLK"; next_state : "D"; clear : "!RESET_B"; }
        pin (CLK) { direction : input; } pin (D) { direction : input; } pin (RESET_B) { direction : input; }
        pin (Q) { direction : output; function : "IQ"; }
    } }''')
    assert quiet_inputs(lib.group("cell","flop"),"D",random.Random(1))=={"CLK":0,"RESET_B":1}


def test_design_example_skips_before_opening_files_without_tools(tmp_path,monkeypatch,capsys):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    from cryo_design_timing import main
    monkeypatch.setattr(sys,"argv",["design","--pdk",str(tmp_path),"--design","missing.v",
                                    "--top","missing","--yosys",str(tmp_path/"absent")])
    main()
    assert "Skipping design timing" in capsys.readouterr().out


def test_accumulator_maps_and_times_with_the_kit_and_installed_tools(tmp_path,monkeypatch):
    root=os.environ.get("IHP_PDK")
    if not root:
        pytest.skip("set IHP_PDK for synthesis and timing")
    yosys=shutil.which(os.environ.get("YOSYS","yosys"))
    sta=shutil.which(os.environ.get("STA","sta"))
    if not yosys or not sta:
        pytest.skip("Yosys and OpenSTA are required")
    ref=Path(root).resolve()/"libs.ref/sg13g2_stdcell/lib/sg13g2_stdcell_typ_1p20V_25C.lib"
    if not ref.is_file():
        pytest.skip("SG13G2 typical timing library is required")
    monkeypatch.syspath_prepend(str(EXAMPLES))
    from cryo_design_timing import measure,synthesis
    count,area,cells=synthesis(tmp_path,str(Path(yosys).resolve()),EXAMPLES/"data/sg13-cryo/accumulator.v",
                                "accumulator",[ref])
    assert count==sum(cells.values()) and count>12 and area>0
    row=measure(str(Path(sta).resolve()),tmp_path,ref,"accumulator","clk",.1)
    assert row["setup_period_ps"]>0 and row["endpoint"].endswith("/D")
    assert row["power_w"]["switching"]>0 and row["power_w"]["leakage"]>0
    pdk=Path(root).resolve()
    osdi=pdk/"libs.tech/ngspice/osdi/psp103.osdi"
    if osdi.is_file() and (pdk/"libs.ref/sg13g2_stdcell/spice/sg13g2_stdcell.spice").is_file():
        from cryo_design_path import transient_path
        models=pdk/"libs.tech/ngspice/models/cornerMOSlv.lib"
        path=transient_path(tmp_path,ref,pdk,"accumulator",model=f'.lib "{models}" mos_tt',osdi=[osdi])
        assert path["cells"]>1 and path["fanout_loads_f"]
        assert path["transistor_ps"]==pytest.approx(path["sta_ps"],rel=.10)


def test_missing_rise_table_excludes_a_partly_characterised_cell(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    from cryo_design_timing import timing_tables
    cell=liberty.loads('''library (demo) { cell (a) { pin (Y) { timing () { related_pin : A;
        cell_rise (x) { values ("0.1"); } cell_fall (x) { values ("0.1"); }
    } } } }''').group("cell","a")
    required=timing_tables(cell)
    arc=cell.group("pin","Y").groups("timing")[0]
    arc.items=[item for item in arc.items if item.name!="cell_rise"]
    assert not required<=timing_tables(cell)


def test_register_fanout_is_buffered_until_opensta_reports_no_violations(tmp_path,monkeypatch):
    root=os.environ.get("IHP_PDK")
    yosys=shutil.which(os.environ.get("YOSYS","yosys"))
    sta=shutil.which(os.environ.get("STA","sta"))
    if not root or not yosys or not sta:
        pytest.skip("SG13G2, Yosys and OpenSTA are required")
    ref=Path(root).resolve()/"libs.ref/sg13g2_stdcell/lib/sg13g2_stdcell_typ_1p20V_25C.lib"
    monkeypatch.syspath_prepend(str(EXAMPLES))
    from cryo_design_timing import measure,synthesis
    import cryo_design_buffer
    args=tmp_path,str(Path(yosys).resolve()),EXAMPLES/"data/sg13-cryo/fanout.v","fanout",[ref]
    sta_args=str(Path(sta).resolve()),tmp_path,ref,"fanout","clk",.1
    with monkeypatch.context() as control:
        control.setattr(cryo_design_buffer,"repair",lambda *args: False)
        synthesis(*args)
        before=measure(*sta_args)
    assert before["violations"]["max_capacitance"]>0 and before["table_excursions"]
    _,_,cells=synthesis(*args)
    assert any("sg13g2_buf_" in name for name in cells)
    after=measure(*sta_args)
    assert after["violations"]==dict(max_capacitance=0,max_slew=0)
    import json
    paths=json.loads((tmp_path/after["library"]/"path.json").read_text())["checks"]
    assert len({p["endpoint"] for p in paths})==len(paths)==5

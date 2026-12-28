import os
from pathlib import Path

import numpy as np
import pytest
from electronsim import liberty


def test_round_trip_preserves_repeated_arcs_strings_templates_and_unknown_groups(tmp_path):
    original = '''/* License */
library (small) {
  time_unit : "1ns";
  lu_table_template (delays) { variable_1 : input_net_transition; index_1 ("0.01, 0.2"); }
  cell ("gate") {
    pin (Y) {
      function : "!(A*B)";
      timing () { related_pin : "A"; when : "B";
        cell_fall (delays) { values ("0.12000000001, 0.16"); }
      }
      timing () { related_pin : "B"; when : "A"; }
    }
    custom (x, y) { info : "a; /*literal*/"; }
  }
}
'''
    lib = liberty.loads(original)
    pin = lib.group("cell", "gate").group("pin", "Y")
    assert pin.attr("function") == "!(A*B)"
    assert [arc.attr("when") for arc in pin.groups("timing")] == ["B", "A"]
    table = pin.groups("timing")[0].group("cell_fall", "delays")
    assert table.rows() == [[.12000000001, .16]]
    output = tmp_path/"copy.lib"
    liberty.write(lib, output)
    assert output.read_text().startswith("/* License */")
    assert liberty.read(output) == lib
    table.set_rows([[.25, .5]])
    assert table.rows() == [[.25, .5]]
    for bad in ('library(x){ a: ; }', 'library(x){', 'library(x){} junk'):
        with pytest.raises(ValueError, match="line"):
            liberty.loads(bad)


def test_complete_kit_library_survives_a_round_trip():
    root = os.environ.get("IHP_PDK")
    if not root:
        pytest.skip("set IHP_PDK for the reference library")
    path = Path(root)/"libs.ref/sg13g2_stdcell/lib/sg13g2_stdcell_typ_1p20V_25C.lib"
    if not path.is_file():
        pytest.skip("typical timing library absent")
    library = liberty.read(path)
    assert len(library.groups("cell")) == 84
    assert liberty.loads(liberty.dumps(library)) == library


def test_batched_slew_and_load_measurements_use_the_reference_units(tmp_path):
    from electronsim.characterize import characterize
    ref = liberty.loads('''library(tiny) {
      time_unit:"1ps"; voltage_unit:"1V"; capacitive_load_unit(1,ff); leakage_power_unit:"1nW";
      nom_voltage:1; nom_temperature:25; default_operating_conditions:typ;
      operating_conditions(typ){temperature:25;voltage:1;process:1;}
      input_threshold_pct_rise:40;input_threshold_pct_fall:60;
      output_threshold_pct_rise:50;output_threshold_pct_fall:50;
      slew_lower_threshold_pct_rise:20;slew_upper_threshold_pct_rise:80;
      slew_lower_threshold_pct_fall:20;slew_upper_threshold_pct_fall:80;
      lu_table_template(t){variable_1:input_net_transition;variable_2:total_output_net_capacitance;
        index_1("2");index_2("8, 16");}
      cell(inv){pin(A){direction:input;capacitance:1;rise_capacitance:1;fall_capacitance:1;}
        pin(Y){direction:output;function:"!A";timing(){related_pin:"A";timing_type:combinational;
          cell_rise(t){values("8,16");} rise_transition(t){values("10,20");}
          cell_fall(t){values("8,16");} fall_transition(t){values("10,20");}}}}
    }''')
    spice=tmp_path/"cells.sp"
    spice.write_text("* hand-written inverter\n.subckt inv Y A VDD VSS\n"
                     "Edrive n VSS VDD A 1\nRout n Y 1k\nCin A VSS 2f\nRleak VDD VSS 1g\n.ends\n")
    got,report=characterize(ref,spice,"",77.,threads=2)
    assert not report["errors"]
    assert ref.attr("nom_temperature")=="25"
    assert float(got.attr("nom_temperature"))==pytest.approx(-196.15)
    cell=got.group("cell","inv")
    assert float(cell.group("pin","A").attr("capacitance"))==pytest.approx(2.,rel=.01)
    assert len(cell.groups("leakage_power"))==2
    assert float(cell.attr("cell_leakage_power"))==pytest.approx(1.,rel=.01)
    arc=cell.group("pin","Y").groups("timing")[0]
    a,b=arc.group("rise_transition","t").rows()[0]
    import math
    assert (a,b)==pytest.approx((8*math.log(4),16*math.log(4)),rel=.02)
    assert len(report["records"])>=8
    # Large template slew and load minima force new measurements on both
    # axes. The original table coordinates still have their original values.
    ref.group("lu_table_template","t").set_rows([[40]],"index_1")
    original,_=characterize(ref,spice,"",77.)
    extended,details=characterize(ref,spice,"",77.,extend_slews=True)
    def table(lib):
        return lib.group("cell","inv").group("pin","Y").groups("timing")[0].group("rise_transition","t")
    t=table(extended)
    assert t.rows("index_1")[0][0] <= t.rows()[0][0]
    assert t.rows("index_2")[0][0] == pytest.approx(2.,rel=.01)
    assert t.rows()[-1][-2:] == table(original).rows()[0]
    assert details["timing_extension"]["runs"] > 0
    ref.group("lu_table_template","t").set_rows([[2]],"index_1")
    # A feedback capacitor sees twice the rail swing after the inverter settles.
    spice.write_text(spice.read_text().replace("Cin A VSS 2f","Cin A VSS 2f\nCfeedback A Y 1f"))
    # The driver of the pin supplies all of that charge, so it is the default.
    ramp,_=characterize(ref,spice,"",77.,pin_charge_window="ramp")
    settled,_=characterize(ref,spice,"",77.)
    a,b=(lib.group("cell","inv") for lib in (ramp,settled))
    assert float(b.group("pin","A").attr("capacitance"))==pytest.approx(4.,rel=.01)
    assert float(a.group("pin","A").attr("capacitance"))<3.5
    assert a.group("pin","Y").groups("timing")==b.group("pin","Y").groups("timing")


def test_a_fast_edge_behind_a_slow_input_is_resolved(tmp_path):
    from electronsim.characterize import characterize
    ref = liberty.loads('''library(tiny) {
      time_unit:"1ps"; voltage_unit:"1V"; capacitive_load_unit(1,ff); leakage_power_unit:"1nW";
      nom_voltage:1; nom_temperature:25; default_operating_conditions:typ;
      operating_conditions(typ){temperature:25;voltage:1;process:1;}
      input_threshold_pct_rise:40;input_threshold_pct_fall:60;
      output_threshold_pct_rise:50;output_threshold_pct_fall:50;
      slew_lower_threshold_pct_rise:20;slew_upper_threshold_pct_rise:80;
      slew_lower_threshold_pct_fall:20;slew_upper_threshold_pct_fall:80;
      lu_table_template(t){variable_1:input_net_transition;variable_2:total_output_net_capacitance;
        index_1("150, 300, 600");index_2("1, 2, 5, 10");}
      cell(inv){pin(A){direction:input;capacitance:1;rise_capacitance:1;fall_capacitance:1;}
        pin(Y){direction:output;function:"!A";timing(){related_pin:"A";timing_type:combinational;
          cell_rise(t){values("1,1,1,1","1,1,1,1","1,1,1,1");} rise_transition(t){values("1,1,1,1","1,1,1,1","1,1,1,1");}
          cell_fall(t){values("1,1,1,1","1,1,1,1","1,1,1,1");} fall_transition(t){values("1,1,1,1","1,1,1,1","1,1,1,1");}}}}
    }''')
    spice = tmp_path/"cells.sp"
    # The output of a stage with a gain of -10 crosses while the input ramps through a tenth of the supply. Its
    # edge is a ramp, late by the 0.1 to 1 ps of the output resistance and the load, and its 20-80 % time is a
    # tenth of the input's; the 50 % point comes a tenth of the input ramp (slew / 0.6) after the input threshold.
    spice.write_text("* gain stage\n.subckt inv Y A VDD VSS\n"
                     "Bdrive n VSS v='min(max(5.5-10*V(A,VSS),0),1)'\nRout n Y 100\nCin A VSS 2f\nRleak VDD VSS 1g\n.ends\n")
    lib, report = characterize(ref, spice, "", 300.)
    assert not report["errors"]
    arc = lib.group("cell", "inv").group("pin", "Y").groups("timing")[0]
    slew, tau = np.array([[150.], [300.], [600.]]), .1*np.array([1., 2., 5., 10.])
    for edge in ("rise", "fall"):
        assert np.allclose(arc.group(edge+"_transition", "t").rows(), slew/10+0*tau, rtol=1e-3, atol=0.)
        assert np.allclose(arc.group("cell_"+edge, "t").rows(), slew/6+tau, rtol=1e-3, atol=0.)


def test_a_loaded_latch_settles_before_the_measured_edge(tmp_path):
    from electronsim.characterize import characterize
    ref = liberty.loads('''library(tiny) {
      time_unit:"1ps"; voltage_unit:"1V"; capacitive_load_unit(1,ff); leakage_power_unit:"1nW";
      nom_voltage:1; nom_temperature:25; default_operating_conditions:typ;
      operating_conditions(typ){temperature:25;voltage:1;process:1;}
      input_threshold_pct_rise:50;input_threshold_pct_fall:50;
      output_threshold_pct_rise:50;output_threshold_pct_fall:50;
      slew_lower_threshold_pct_rise:20;slew_upper_threshold_pct_rise:80;
      slew_lower_threshold_pct_fall:20;slew_upper_threshold_pct_fall:80;
      lu_table_template(t){variable_1:input_net_transition;variable_2:total_output_net_capacitance;
        index_1("2");index_2("10, 30, 100");}
      cell(latch){latch(IQ,IQN){enable:"G";data_in:"D";}
        pin(D){direction:input;capacitance:1;} pin(G){direction:input;clock:true;capacitance:1;}
        pin(Q){direction:output;function:"IQ";
          timing(){related_pin:"D";timing_type:combinational;
            cell_rise(t){values("7,21,70");} rise_transition(t){values("14,42,140");}
            cell_fall(t){values("7,21,70");} fall_transition(t){values("14,42,140");}}
          timing(){related_pin:"G";timing_type:rising_edge;
            cell_rise(t){values("7,21,70");} rise_transition(t){values("14,42,140");}
            cell_fall(t){values("7,21,70");} fall_transition(t){values("14,42,140");}}}}
    }''')
    spice = tmp_path/"cells.sp"
    # A stored voltage behind a switch, and 1 kOhm to the load. The output is a relaxation with RC, 100 ps at the
    # heaviest load, if it starts from the rail. It starts at 0 V, and a 1 is written just before a falling edge.
    spice.write_text("* latch\n.subckt latch Q D G VDD VSS\nS1 D s G VSS gate\nCs s VSS 0.01f\nRs s VSS 1t\nEq n VSS s VSS 1\nRout n Q 1k\n"
                     "Rleak VDD VSS 1g\n.model gate sw(vt=0.5 vh=-0.1 ron=10 roff=1e15)\n.ends\n")
    lib, report = characterize(ref, spice, "", 300.)
    assert not report["errors"]
    tau = np.array([10., 30., 100.])
    for arc in lib.group("cell", "latch").group("pin", "Q").groups("timing"):
        for edge in ("rise", "fall"):
            assert np.allclose(arc.group("cell_"+edge, "t").rows()[0], np.log(2)*tau, rtol=.02, atol=.1), (arc.attr("related_pin"), edge)
            assert np.allclose(arc.group(edge+"_transition", "t").rows()[0], np.log(4)*tau, rtol=.02, atol=0.)


def test_one_bad_batch_point_does_not_stop_its_siblings():
    import json
    from electronsim import _core
    point=dict(step=1e-11,stop=1e-9,measures=[dict(signal="v(out)",kind="last")])
    body=[dict(netlist="test\nVx out 0 1\nR out 0 1k\n",
               states=[dict(initial={},points=[dict(point,loads={"r":1e-12}),point])])]
    one,two=json.loads(_core.characterize_batch(json.dumps(body),[],2))[0][0]
    assert "not a capacitor" in one["error"]
    assert two["values"]==pytest.approx([1.])


@pytest.mark.parametrize("ramp",[20e-12,33e-12])
def test_current_at_rest_is_the_leakage_when_the_circuit_settles_inside_one_step(ramp):
    import json
    from electronsim import _core
    # 1 ohm and 2 fF settle in 2 fs and the steps are 5 ps long. Before and
    # after the edge the supply delivers 1 V over the two resistances, and
    # the edge returns 2 fF times 1 V to it.
    netlist="rest\nVdd vdd 0 1\nVin b 0 0\nR1 vdd a 1\nC1 a b 2f\nRleak a 0 1meg\n"
    start,stop=100e-12,1e-9
    point=dict(step=5e-12,stop=stop,waves={"vin":[[0,0,0],[2e-10,0,0],[2e-10+ramp,1,0]]},
               measures=[{"signal":"i(vdd)","kind":kind,"from":start} for kind in ("integral","first","last")])
    body=[dict(netlist=netlist,states=[dict(initial={"vin":0.},points=[point])])]
    charge,before,after=json.loads(_core.characterize_batch(json.dumps(body),[],1))[0][0][0]["values"]
    leak=-1/(1e6+1)
    assert before==pytest.approx(leak,rel=1e-3,abs=0.)
    assert after==pytest.approx(leak,rel=1e-3,abs=0.)
    assert charge-leak*(stop-start)==pytest.approx(2e-15,rel=1e-3,abs=0.)


def first_corner(group):
    for item in group.items:
        if isinstance(item, liberty.Group):
            first_corner(item)
        elif isinstance(item, liberty.Call) and item.name in ("index_1", "index_2", "values"):
            group.set_rows([[group.rows(item.name)[0][0]]], item.name)


def test_settled_charge_between_two_rest_states_does_not_depend_on_the_direction():
    from electronsim.characterize import characterize
    root = os.environ.get("IHP_PDK")
    if not root:
        pytest.skip("set IHP_PDK for the cells")
    folder = Path(root)/"libs.ref/sg13g2_stdcell"
    path = folder/"lib/sg13g2_stdcell_typ_1p20V_25C.lib"
    netlist = folder/"spice/sg13g2_stdcell.spice"
    if not path.is_file() or not netlist.is_file():
        pytest.skip("standard-cell reference files absent")
    ref = liberty.read(path)
    names = ["sg13g2_inv_1","sg13g2_buf_1","sg13g2_buf_4"]
    for name in names:
        first_corner(ref.group("cell",name))
    for template in ref.groups("lu_table_template") + ref.groups("power_lut_template"):
        first_corner(template)
    model = Path(__file__).resolve().parents[1]/"examples/data/sg13-cryo/sg13_lv.spice"
    lib,_ = characterize(ref,netlist,f'.include "{model}"',4.2,cells=names,threads=2)
    # One input has two rest states, and the charge that takes the cell from
    # one to the other returns on the way back.
    for name in names:
        pin = lib.group("cell",name).group("pin","A")
        rise,fall = (float(pin.attr(edge+"_capacitance")) for edge in ("rise","fall"))
        assert rise==pytest.approx(fall,rel=.005)


def test_cold_switching_energy_of_a_gate_is_that_of_the_kit_at_every_load():
    from electronsim.characterize import characterize
    root = os.environ.get("IHP_PDK")
    if not root:
        pytest.skip("set IHP_PDK for the cells")
    folder = Path(root)/"libs.ref/sg13g2_stdcell"
    path = folder/"lib/sg13g2_stdcell_typ_1p20V_25C.lib"
    netlist = folder/"spice/sg13g2_stdcell.spice"
    if not path.is_file() or not netlist.is_file():
        pytest.skip("standard-cell reference files absent")
    ref = liberty.read(path)
    first_row = lambda lib: (lib.group("cell","sg13g2_nor3_1").group("pin","Y").groups("internal_power")[0]
                             .groups("rise_power")[0].rows()[0])
    # The kit gives 7.3 to 7.5 fJ for the rising output at the fastest input,
    # whatever the load. Cooling changes the capacitances by a few percent.
    kit = first_row(ref)
    assert len(kit)==7 and all(.0072<x<.0076 for x in kit)
    model = Path(__file__).resolve().parents[1]/"examples/data/sg13-cryo/sg13_lv.spice"
    lib,_ = characterize(ref,netlist,f'.include "{model}"',4.2,cells=["sg13g2_nor3_1"],threads=2)
    assert first_row(lib)==pytest.approx(kit,rel=.15,abs=0.)


def test_cold_flip_flop_has_clock_reset_and_data_constraints_at_the_first_table_corner():
    from electronsim.characterize import characterize

    root = os.environ.get("IHP_PDK")
    if not root:
        pytest.skip("set IHP_PDK for the flip-flop fixture")
    folder = Path(root)/"libs.ref/sg13g2_stdcell"
    path = folder/"lib/sg13g2_stdcell_typ_1p20V_25C.lib"
    netlist = folder/"spice/sg13g2_stdcell.spice"
    if not path.is_file() or not netlist.is_file():
        pytest.skip("standard-cell reference files absent")
    ref = liberty.read(path)
    cell = ref.group("cell", "sg13g2_dfrbp_1")
    # One actual reference corner exercises every type of sequential search
    # without running the characterization of a complete 7 x 7 library.
    first_corner(cell)
    for template in ref.groups("lu_table_template") + ref.groups("power_lut_template"):
        first_corner(template)
    # With zero external load the sum of the selected input and output
    # groups must recover the independently measured unloaded event.
    for template in ref.groups("power_lut_template"):
        if template.attr("variable_2")=="total_output_net_capacitance":
            template.set_rows([[0.]],"index_2")
    model = Path(__file__).resolve().parents[1]/"examples/data/sg13-cryo/sg13_lv.spice"
    lib, report = characterize(ref, netlist, f'.include "{model}"', 77, cells=[cell.label], threads=2)
    result = lib.group("cell", cell.label)
    assert len(result.group("pin", "Q").groups("timing")) == 2
    constraints = {r.timing_type for r in report["records"] if r.quantity.endswith("_constraint")}
    assert constraints == {"setup_rising", "hold_rising", "min_pulse_width", "recovery_rising", "removal_rising"}
    assert any(r.value > 0 for r in report["records"] if r.quantity == "cell_rise" and r.arc == "CLK")

    from electronsim.characterize import Conditions,logic
    events=report["sequential_events"][cell.label]
    assert len(events)==36
    assert any(r.quantity=="rise_power" and r.pin=="Q_N" and r.arc=="CLK" for r in report["records"])
    for event in events:
        src=event["pin"]
        state=event["inputs"]|{"Q":event["stored"],"Q_N":1-event["stored"]}
        energy=0.
        for owner in [src,*event["outputs"]]:
            arcs=[a for a in result.group("pin",owner).groups("internal_power")
                  if a.attr("related_pin",owner)==src and logic(a.attr("when","1"),state)]
            assert len(arcs)==1
            edge="fall_power" if state[owner] else "rise_power"
            amount=arcs[0].groups(edge)[0].rows()[0][0]
            if owner==src and event["outputs"]:
                assert amount==0
            if owner!=src:
                assert owner in arcs[0].attr("when").replace("!","").split(" & ")
                assert arcs[0].groups("rise_power")[0].rows()==arcs[0].groups("fall_power")[0].rows()
            energy+=amount*Conditions(ref).energy*1e15
        assert energy==pytest.approx(event["unloaded_energy_fj"],abs=.02)


def test_cold_latch_hidden_energy_uses_quiescent_supply_current():
    root=os.environ.get("IHP_PDK")
    if not root:
        pytest.skip("set IHP_PDK for the latch fixture")
    import json
    from electronsim import _core
    from electronsim.characterize import Cell,Conditions,_headers,sequential_power
    folder=Path(root)/"libs.ref/sg13g2_stdcell"
    netlist=folder/"spice/sg13g2_stdcell.spice"
    path=folder/"lib/sg13g2_stdcell_slow_1p08V_125C.lib"
    if not path.is_file() or not netlist.is_file():
        pytest.skip("slow standard-cell reference files absent")
    lib=liberty.read(path)
    cell=lib.group("cell","sg13g2_dlhq_1")
    for template in lib.groups("power_lut_template"):
        first_corner(template)
    model=Path(__file__).resolve().parents[1]/"examples/data/sg13-cryo/ss/sg13_lv.spice"
    fix=Cell(cell,Conditions(lib),_headers(netlist)[cell.label],f'.include "{model}"',netlist,4.2-273.15)
    plan=sequential_power.plan(fix)
    data=json.loads(_core.characterize_batch(json.dumps([fix.bench]),[],1))[0]
    events=sequential_power.finish(fix,data,plan)
    e=next(e for e in events if e["pin"]=="D" and e["rising"] and not e["stored"] and not e["inputs"]["GATE"])
    # The opaque latch draws about 0.925 fJ over this event. Its transient
    # endpoint still carries displacement current and gives a spurious -13 fJ.
    assert e["unloaded_energy_fj"]==pytest.approx(.925,abs=.03)


@pytest.mark.parametrize("first,last,back,width", [(.5,.5,1.,1.), (.3,.4,2.,1.5)])
def test_minimum_width_preserves_the_specified_slope_and_full_voltage_swing(first,last,back,width):
    import json
    from electronsim import _core

    ramp = 1e-9
    pulse = dict(source="vclk", center=2*ramp, ramp=ramp, return_ramp=back*ramp,
                 leading_fraction=first, trailing_fraction=last, voltage=1., high=True)
    # This receiver would recognize a 60% amplitude runt. A full-swing clock
    # must reach its rail between the two specified input thresholds.
    point = dict(stop=7*ramp, step=ramp/20, pulse=pulse,
                 measures=[dict(signal="v(clk)", kind="max")],
                 search=dict(low=0., high=3*ramp, resolution=ramp/200, quiet=[1., .6]))
    body = [dict(netlist="clock pulse\nVclk clk 0 0\nR clk 0 1k\n",
                 states=[dict(initial={}, points=[point])])]
    got = json.loads(_core.characterize_batch(json.dumps(body), [], 1))[0][0][0]
    assert got["values"] == pytest.approx([width*ramp], abs=1e-15)

def test_special_cell_fixtures_measure_the_reference_arcs():
    from electronsim.characterize import characterize
    root = os.environ.get("IHP_PDK")
    if not root:
        pytest.skip("set IHP_PDK for the clock, preset and high-impedance fixtures")
    folder = Path(root)/"libs.ref/sg13g2_stdcell"
    path = folder/"lib/sg13g2_stdcell_typ_1p20V_25C.lib"
    spice = folder/"spice/sg13g2_stdcell.spice"
    if not path.is_file() or not spice.is_file():
        pytest.skip("standard-cell reference files absent")
    ref = liberty.read(path)
    names = ["sg13g2_"+s for s in ("lgcp_1","slgcp_1","sdfbbp_1","ebufn_2")]
    for cell in names:
        first_corner(ref.group("cell",cell))
    for template in ref.groups("lu_table_template")+ref.groups("power_lut_template"):
        first_corner(template)
    model = Path(__file__).resolve().parents[1]/"examples/data/sg13-cryo/sg13_lv.spice"
    result,report = characterize(ref,spice,f'.include "{model}"',300,cells=names,threads=2)
    for name in names:
        have=result.group("cell",name)
        for pin in ref.group("cell",name).groups("pin"):
            expected=pin.groups("timing")
            assert len(have.group("pin",pin.label).groups("timing"))==len(expected),report["errors"]
    records=report["records"]
    for kind in ("three_state_enable","three_state_disable","non_seq_hold_rising","non_seq_setup_rising"):
        assert any(r.timing_type==kind for r in records)


def test_counter_activity_includes_simultaneous_pin_transitions(tmp_path, monkeypatch):
    import runpy
    import numpy as np
    examples = Path(__file__).resolve().parents[1]/"examples"
    monkeypatch.syspath_prepend(str(examples))
    export = runpy.run_path(str(examples/"cryo_counter_timing.py"))["activity_vcd"]
    class Count:
        time = np.array([0., 1e-9, 2e-9])
        def __getitem__(self, signal):
            return np.array([0.,1.2,0.] if signal=="v(q0)" else [0.,0.,0.])
    path=tmp_path/"activity.vcd"
    export(path,Count(),0.,2e-9,1.2)
    body=path.read_text()
    # q0 drives a top-level port, ff0/Q, xor1/B and and1/A.
    assert body.count("#500000\n")==4
    assert body.count("#1500000\n")==4
    assert body.endswith("#2000000\n")
